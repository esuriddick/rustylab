#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import math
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
class TestTExamples:
    def test_rvs(self):
        assert rl.t.rvs(10.0, 0.0, 1.0, 5, 123).to_list() == [1.5680702373131492, 0.12189640391790495, 0.16324109657746308, 0.369290223368204, -1.5298897002710081]
        assert rl.t.rvs(5.0, -10.0, 1.0, 1, 123).to_list() == [-8.509290713506259]
        assert rl.t.rvs(2, 0, 2, random_state = 123).to_list() == [2.7817783718359705]

    def test_pdf(self):
        assert rl.t.pdf(0.0, 2.0) == 0.3535533905932742
        assert rl.t.pdf(0.5, 7.0, 5.0, 10.0) == 0.03434868995251074
        assert rl.t.pdf(-1.0, 20.3, -2.5, 7.5) == 0.051451460415562485

    def test_cdf(self):
        assert rl.t.cdf(0.0, 2.0) == 0.5
        assert rl.t.cdf(0.5, 7.0, 5.0, 10.0) == 0.33315776110271156
        assert rl.t.cdf(-1.0, 20.3, -2.5, 7.5) == 0.5782647335171969

    def test_sf(self):
        assert rl.t.sf(0.0, 2.0) == 0.5
        assert rl.t.sf(0.5, 7.0, 5.0, 10.0) == 0.6668422388972884
        assert rl.t.sf(-1.0, 20.3, -2.5, 7.5) == 0.4217352664828031

    def test_ppf(self):
        assert rl.t.ppf(0.5, 2.0) == 0.0
        assert rl.t.ppf(0.3331577611027119, 7.0, 5.0, 10.0) == 0.5000000000000082
        assert rl.t.ppf(0.578264733517196, 20.3, -2.5, 7.5) == -1.0000000000000182

    def test_isf(self):
        assert rl.t.isf(0.5, 2.0) == 0.0
        assert rl.t.isf(0.6668422388972883, 7.0, 5.0, 10.0) == 0.5000000000000021
        assert rl.t.isf(1e-12, 7.0) == 104.02182926264722

    def test_median(self):
        assert rl.t.median(5.0) == 0.0
        assert rl.t.median(10.0, 2.0, 3.0) == 2.0
        assert rl.t.median(2.5, -1.0, 0.5) == -1.0

    def test_mean(self):
        assert rl.t.mean(5.0) == 0.0
        assert rl.t.mean(10.0, 2.0, 3.0) == 2.0
        assert math.isnan(rl.t.mean(0.5, 3.0))

    def test_var(self):
        assert rl.t.var(5.0) == 1.6666666666666667
        assert rl.t.var(2.5, 3.0, 2.0) == 20.0
        assert rl.t.var(1.5) == float('inf')

    def test_std(self):
        assert rl.t.std(5.0) == 1.2909944487358056
        assert rl.t.std(2.5, 3.0, 2.0) == 4.47213595499958
        assert rl.t.std(1.5) == float('inf')

    def test_interval(self):
        assert rl.t.interval(0.95, 10.0) == (-2.228138851986274, 2.228138851986274)
        assert rl.t.interval(0.99, 5.0, 5.0, 2.0) == (-3.064285967110454, 13.064285967110454)
        assert rl.t.interval(0.90, 3.0, 0.0, 2.0) == (-4.706726869603648, 4.706726869603648)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestTPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [-1.0, 0.0, 2.0], "df": [5.0, 10.0, 30.0]})
        out = lf.with_columns(
            pdf      = expr.stats.t.pdf("x", "df"),
            cdf      = expr.stats.t.cdf("x", "df"),
            sf       = expr.stats.t.sf("x", "df"),
            ppf      = expr.stats.t.ppf(pl.lit(0.5), "df"),
            isf      = expr.stats.t.isf(pl.lit(0.5), "df"),
            median   = expr.stats.t.median("df"),
            mean     = expr.stats.t.mean("df"),
            var      = expr.stats.t.var("df"),
            std      = expr.stats.t.std("df"),
            rvs      = expr.stats.t.rvs("df", random_state=1),
            interval = expr.stats.t.interval(pl.lit(0.95), "df"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- T.RVS(df, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestTRVS:
    def test_01(self):
        params = [
            (1,    0.0,    1.0,  3,      123),
            (5,    0.0,    1.0,  100,    42),
            (2,    5.0,    2.0,  5000,   123),
            (10,  -2.0,    1.0,  5000,   123),
            (1000, 0.0,    1.0,  5000,   123),
            (20,   0.0,    4.0,  2000,   123),
            (3,    10.0,   0.0,  10,     123),
            (7,    2.0,    0.0,  10,     123),
        ]
        for df, loc, scale, size, seed in params:
            out = np.array(rl.t.rvs(df, loc, scale, size, seed))
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        dfs    = rng.uniform(4.5, 100.0, 10)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for df, loc, scale, seed in zip(dfs, locs, scales, seeds):
            out1 = rl.t.rvs(df, loc, scale, 50, int(seed))
            out2 = rl.t.rvs(df, loc, scale, 50, int(seed))
            assert np.array_equal(out1, out2)
 
        for df, loc, scale, seed in zip(dfs, locs, scales, seeds):
            samples = np.array(rl.t.rvs(df, loc, scale, n, int(seed)))
            var     = (scale ** 2) * df / (df - 2)
            kurt    = 6.0 / (df - 4)
            mu4     = (kurt + 3.0) * var ** 2
            se_mean = np.sqrt(var / n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - loc) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
    def test_03(self):
        params = [
            (5,    1e10,   1.0,    1000,   123),
            (5,   -1e10,   1.0,    1000,   123),
            (10,   0.0,    1e-6,   1000,   123),
            (10,   0.0,    1e6,    1000,   123),
            (20,   1e6,    1e3,    1000,   123),
            (3,    1e10,   0.0,    100,    123),
            (1000, 0.0,    1.0,    200000, 123),
        ]
        for df, loc, scale, size, seed in params:
            out = np.array(rl.t.rvs(df, loc, scale, size, seed))
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for df in [0, -1, -5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.rvs(df, 0, 1, 5)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.rvs(2, loc, 1, 5)
 
    def test_06(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.rvs(2, 0, scale, 5)
 
    def test_07(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.t.rvs(2, 0, 1, size)
 
    def test_08(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.t.rvs(2, 0, 1, 5, random_state)

    def test_09(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.t.rvs(pl.Series([1.0, 2.0]))
        with pytest.raises(Exception):
            rl.t.rvs(5.0, pl.Series([0.0, 5.0]))
        with pytest.raises(Exception):
            rl.t.rvs(5.0, 0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"df": [8.0] * 7})
            .select(d = expr.stats.t.rvs("df", random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        assert all(np.isfinite(v) for v in out["d"].to_list())

        # Unlike chi2, the support is all of R: over enough rows both signs appear
        vals = (pl.LazyFrame({"df": [8.0] * 500})
            .select(d = expr.stats.t.rvs("df", random_state=123))
            .collect())["d"].to_list()
        assert any(v < 0.0 for v in vals) and any(v > 0.0 for v in vals)

        # Same seed, same values
        again = (pl.LazyFrame({"df": [8.0] * 7})
            .select(d = expr.stats.t.rvs("df", random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"df": [8.0] * 200})
            .select(d = expr.stats.t.rvs("df", random_state=123))
            .collect())["d"].to_list() != rl.t.rvs(8.0, 0.0, 1.0, 200, 123).to_list()

    def test_10(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"df": [8.0] * 100_000})
        e = expr.stats.t.rvs("df", random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit 16 identical 62 500-row morsels
        assert a[:62_500] != a[62_500:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        frame = pl.DataFrame({"df": [8.0] * 50}).with_row_index("i")
        f = frame.with_columns(d = expr.stats.t.rvs("df", random_state=7, index="i"))
        g = frame.reverse().with_columns(d = expr.stats.t.rvs("df", random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

        # `df < 2` makes `half_df < 1`, which takes the boosted branch of the gamma
        # sampler inside `rvs_at`. That branch consumes a variable number of words per
        # draw, so the row keying has to survive it too
        lf = pl.LazyFrame({"df": [0.5] * 100_000})
        e = expr.stats.t.rvs("df", random_state=321)
        assert lf.select(d = e).collect(engine="in-memory")["d"].to_list() == \
               lf.select(d = e).collect(engine="streaming")["d"].to_list()

        # Both gamma branches are reachable inside one column, and neither leaks into
        # the other: df = 1.5 boosts, df = 8.0 does not
        mixed = (pl.LazyFrame({"df": [1.5, 8.0] * 5_000})
            .select(d = expr.stats.t.rvs("df", random_state=17)))
        assert mixed.collect(engine="in-memory")["d"].to_list() == \
               mixed.collect(engine="streaming")["d"].to_list()

    def test_11(self):
        # Per-row parameters. `rvs_at` depends only on this row's own
        # `(df, loc, scale, seed, index)`, so `loc` and `scale` act exactly as the
        # affine map they are: same seed, same index, same underlying variate.
        base = (pl.LazyFrame({"df": [8.0, 8.0], "loc": [0.0, 0.0], "scale": [1.0, 1.0]})
            .select(d = expr.stats.t.rvs("df", "loc", "scale", random_state=99))
            .collect())["d"].to_list()
        shifted = (pl.LazyFrame({"df": [8.0, 8.0], "loc": [0.0, 100.0], "scale": [1.0, 1.0]})
            .select(d = expr.stats.t.rvs("df", "loc", "scale", random_state=99))
            .collect())["d"].to_list()
        stretched = (pl.LazyFrame({"df": [8.0, 8.0], "loc": [0.0, 0.0], "scale": [1.0, 3.0]})
            .select(d = expr.stats.t.rvs("df", "loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert shifted[0] == base[0] and stretched[0] == base[0]
        assert shifted[1] == pytest.approx(base[1] + 100.0, abs=abs_thresh, rel=rel_thresh)
        assert stretched[1] == pytest.approx(base[1] * 3.0, abs=abs_thresh, rel=rel_thresh)

        # `scale == 0` is degenerate and `rvs_at` short-circuits it without touching the
        # generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"df": [8.0] * 32})
            .select(d = expr.stats.t.rvs("df", 7.0, 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"df": [8.0] * 32})
            .select(d = expr.stats.t.rvs("df", 7.0, 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"df": [8.0, None, 0.0, -1.0, float("inf"), float("nan")]})
            .select(d = expr.stats.t.rvs("df", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # df <= 0
        assert out[3] is None                      # df <= 0
        assert out[4] is None                      # df not finite
        assert out[5] is None                      # df not finite

        out = (pl.LazyFrame({"scale": [1.0, -1.0, float("inf"), None]})
            .select(d = expr.stats.t.rvs(8.0, 0.0, "scale", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # scale < 0
        assert out[2] is None                      # scale not finite
        assert out[3] is None                      # null in

        assert (pl.LazyFrame({"loc": [0.0, float("inf")]})
            .select(d = expr.stats.t.rvs(8.0, "loc", random_state=1))
            .collect())["d"].to_list()[1] is None  # loc not finite

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.t.rvs(8.0, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02. `df = 8` keeps the fourth moment
        # finite (it needs df > 4), which is what makes the variance check meaningful.
        n_draws = 100_000
        df, loc, scale = 8.0, 0.0, 2.0
        vals = (pl.LazyFrame({"df": [df] * n_draws})
            .select(d = expr.stats.t.rvs("df", loc, scale, random_state=2024))
            .collect())["d"]
        var     = (scale ** 2) * df / (df - 2.0)
        kurt    = 6.0 / (df - 4.0)
        mu4     = (kurt + 3.0) * var ** 2
        se_mean = (var / n_draws) ** 0.5
        se_var  = (max(mu4 - var ** 2, 0.0) / n_draws) ** 0.5
        assert abs(vals.mean() - loc) < 6 * se_mean
        assert abs(vals.var() - var) < 6 * se_var

        # The heavy tail is really there: a t(2) column strays far further from `loc`
        # than a normal-like t(1000) one, at the same seed
        heavy = (pl.LazyFrame({"df": [2.0] * 20_000})
            .select(d = expr.stats.t.rvs("df", random_state=31))
            .collect())["d"]
        light = (pl.LazyFrame({"df": [1000.0] * 20_000})
            .select(d = expr.stats.t.rvs("df", random_state=31))
            .collect())["d"]
        assert heavy.abs().max() > light.abs().max()

    def test_12(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "df": [8.0] * 100})
        d = frame.with_columns(
            d = expr.stats.t.rvs("df", random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.t.rvs("df", random_state=5)))["df"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.t.rvs("df").over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.t.rvs("df", random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # With the index riding along with the row, grouping order stops mattering:
        # shuffling before the `over` and sorting back reproduces the ungrouped result
        indexed = frame.with_row_index("i")
        plain = indexed.with_columns(
            d = expr.stats.t.rvs("df", random_state=5, index="i"))["d"].to_list()
        grouped = (indexed.reverse()
            .with_columns(d = expr.stats.t.rvs("df", random_state=5, index="i").over("g"))
            .sort("i"))["d"].to_list()
        assert grouped == plain

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"df": [8.0] * 100}).with_columns(
            x = expr.stats.t.rvs("df", random_state=1),
            y = expr.stats.t.rvs("df", random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_13(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"df": [8.0] * 4})
                .select(d = expr.stats.t.rvs("df", random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(np.isfinite(v) for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"df": [8.0] * 50})
                .select(d = expr.stats.t.rvs("df", random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.t.rvs("df", random_state=random_state)
#-----------------------------------------------------------------------------#
# ---- T.PDF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
def t_pdf_exact(x, df, loc, scale):
    X = (mp.mpf(x) - mp.mpf(loc)) / mp.mpf(scale)
    DF = mp.mpf(df)
    norm = mp.gamma((DF+1)/2) / (mp.sqrt(DF*mp.pi) * mp.gamma(DF/2))
    return float(norm * (1 + X*X/DF)**(-(DF+1)/2) / mp.mpf(scale))

class TestTPDF:
    def test_01(self):
        xs     = np.array([0, 0.5, -1, 0.5, 3, 6, 5, 7, -3, 0, 0, 0, 0, 100, -100, 0.123, 0, -1.2345])
        dfs    = np.array([2, 7, 20.3, 20, 2.5, 10, 1.5, 0.25, 100, 5, 5, 10.3, 85.7, 25, 25, 0.456, 2, 6789])
        locs   = np.array([0, 5, -2.5, 0, 0, 0, 5, 5, -5, 0, 0, 0, 0, 0, 0, 0.789, 0, 0])
        scales = np.array([1, 10, 7.5, 1, 1, 1, 1, 2, 2, 100, 0.01, 1e-6, 1e6, 1, 1, 1, float('inf'), 1])
        outs = np.array([rl.t.pdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = np.array([t_pdf_exact(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.pdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.pdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, -1e10, 1e6, -1e6, 0.0, 0.0, 1e-300, -1e-300])
        dfs    = np.array([ 5.0,   5.0, 5.0,  5.0, 1e6, 0.5,   10.0,    10.0])
        locs   = np.array([ 0.0,   0.0, 0.0,  0.0, 0.0, 0.0,    0.0,     0.0])
        scales = np.array([ 1.0,   1.0, 1.0,  1.0, 1.0, 1.0,    1.0,     1.0])
        outs = np.array([rl.t.pdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.pdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.pdf(0.0, 2.0, 0.0, float('inf')) == 0.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.pdf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.pdf(0.0, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.pdf(0.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.pdf(0.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.t.pdf(pl.Series([0.5, 2.0]), 7.0).to_list() == [
            rl.t.pdf(0.5, 7.0), rl.t.pdf(2.0, 7.0)
        ]
        assert rl.t.pdf(2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.t.pdf(2.0, 1.0), rl.t.pdf(2.0, 5.0)
        ]
        assert rl.t.pdf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]),
                        pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.t.pdf(0.5, 1.0, 0.0, 1.0), rl.t.pdf(2.0, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.pdf(pl.Series([0.5, 2.0]), pl.Series([7.0])).to_list() == [
            rl.t.pdf(0.5, 7.0), rl.t.pdf(2.0, 7.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.pdf(pl.Series("x", [0.5, 2.0]), 7.0).name == "x"
        assert rl.t.pdf(2.0, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.t.pdf(pl.Series([0.5, 2.0]), 7.0).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.t.pdf(pl.Series([1, 2]), 7.0).to_list() == [
            rl.t.pdf(1.0, 7.0), rl.t.pdf(2.0, 7.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "df": [1.0, 5.0], "scale": [1.0, 2.0]})
        assert rl.t.pdf(frame["x"], frame["df"], 0.0, frame["scale"]).to_list() == [
            rl.t.pdf(0.5, 1.0, 0.0, 1.0), rl.t.pdf(2.0, 5.0, 0.0, 2.0)
        ]

        # The density is symmetric about `loc`, row by row
        assert rl.t.pdf(pl.Series([-2.0, -1.0, 0.0, 1.0, 2.0]), 7.0).to_list() == \
               rl.t.pdf(pl.Series([2.0, 1.0, 0.0, -1.0, -2.0]), 7.0).to_list()

        # Input Violations
        assert rl.t.pdf(pl.Series([2.0, None]), 7.0).to_list()[1] is None
        assert rl.t.pdf(2.0, pl.Series([7.0, None])).to_list()[1] is None
        assert rl.t.pdf(2.0, 7.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.t.pdf(2.0, 7.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.pdf(pl.Series([None, None]), 7.0).to_list())
        assert rl.t.pdf(pl.Series([2.0, float("inf")]), 7.0).to_list()[1] is None      # x not finite
        assert rl.t.pdf(pl.Series([2.0, float("-inf")]), 7.0).to_list()[1] is None     # x not finite
        assert rl.t.pdf(pl.Series([2.0, float("nan")]), 7.0).to_list()[1] is None      # x not finite
        assert rl.t.pdf(2.0, pl.Series([7.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.t.pdf(2.0, pl.Series([7.0, -1.0])).to_list()[1] is None              # df <= 0
        assert rl.t.pdf(2.0, pl.Series([7.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.t.pdf(2.0, pl.Series([7.0, float("nan")])).to_list()[1] is None      # df not finite
        assert rl.t.pdf(2.0, 7.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.t.pdf(2.0, 7.0, pl.Series([0.0, float("nan")])).to_list()[1] is None # loc not finite
        assert rl.t.pdf(2.0, 7.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.t.pdf(2.0, 7.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None    # scale <= 0
        assert rl.t.pdf(2.0, 7.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.t.pdf(2.0, 7.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # The far tails underflow to 0, which is a value and not a violation
        assert rl.t.pdf(pl.Series([1e160, -1e160]), 7.0).to_list() == [0.0, 0.0]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.pdf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.pdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.pdf(0.5, 1.0, 0.0, 1.0), rl.t.pdf(2.0, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.pdf("x", "df", "loc", "scale"))
        assert out.columns == ["x", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.pdf(pl.col("x"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [-1.0, 2.0]})
            .select(result = expr.stats.t.pdf("x", 7.0))
            .collect())["result"].to_list() == [rl.t.pdf(-1.0, 7.0), rl.t.pdf(2.0, 7.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [-1.0, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.t.pdf("x", 7.0, "loc"))
            .collect())["result"].to_list() == [rl.t.pdf(-1.0, 7.0), rl.t.pdf(2.0, 7.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.t.pdf("x", 7.0))
            .collect())["result"].to_list() == [rl.t.pdf(0.5, 7.0), None, None, None]
        assert (pl.LazyFrame({"df": [7.0, 0.0, -1.0, None]})
            .select(result = expr.stats.t.pdf(2.0, "df"))
            .collect())["result"].to_list() == [rl.t.pdf(2.0, 7.0), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan"), None]})
            .select(result = expr.stats.t.pdf(2.0, 7.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.pdf(2.0, 7.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.t.pdf("x", 4.5, 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- T.CDF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTCDF:
    def test_01(self):
        xs     = np.array([0.0, 0.5, -1.0, -1.2345,  0.5, 3.0, 6.0, 5.0,  7.0, -3.0, 0.0,  0.0,  0.0,  0.0, 100.0, -100.0])
        dfs    = np.array([2.0, 7.0, 20.3,  6789.0, 20.0, 2.5, 10.0, 1.5, 0.25, 100.0, 5.0,  5.0, 10.3, 85.7,  25.0,   25.0])
        locs   = np.array([0.0, 5.0, -2.5,     0.0,  0.0, 0.0,  0.0, 5.0,  5.0,  -5.0, 0.0,  0.0,  0.0,  0.0,   0.0,    0.0])
        scales = np.array([1.0,10.0,  7.5,     1.0,  1.0, 1.0,  1.0, 1.0,  2.0,   2.0, 100.0, 0.01, 1e-6, 1e6,   1.0,    1.0])
        outs = np.array([rl.t.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.cdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.cdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, -1e10, 100.0, -100.0, 0.0,   0.0,  0.0,   0.0, 1e6,          0.0])
        dfs    = np.array([25.0,  25.0,  25.0,   25.0,  5.0,   5.0, 10.3, 85.7, 1e6,          1.0])
        locs   = np.array([ 0.0,   0.0,   0.0,    0.0,  0.0,   0.0,  0.0,  0.0, 0.0,          0.0])
        scales = np.array([ 1.0,   1.0,   1.0,    1.0, 100.0, 0.01, 1e-6,  1e6, 1.0, float('inf')])
        outs = np.array([rl.t.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.cdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.cdf(-1.2345, 6789.0) == pytest.approx(1.0 - rl.t.cdf(1.2345, 6789.0), abs=abs_thresh, rel=rel_thresh)
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.cdf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.cdf(0.0, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.cdf(0.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.cdf(0.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.t.cdf(pl.Series([0.5, 2.0]), 7.0).to_list() == [
            rl.t.cdf(0.5, 7.0), rl.t.cdf(2.0, 7.0)
        ]
        assert rl.t.cdf(2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.t.cdf(2.0, 1.0), rl.t.cdf(2.0, 5.0)
        ]
        assert rl.t.cdf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]),
                        pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.t.cdf(0.5, 1.0, 0.0, 1.0), rl.t.cdf(2.0, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.cdf(pl.Series([0.5, 2.0]), pl.Series([7.0])).to_list() == [
            rl.t.cdf(0.5, 7.0), rl.t.cdf(2.0, 7.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.cdf(pl.Series("x", [0.5, 2.0]), 7.0).name == "x"
        assert rl.t.cdf(2.0, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.t.cdf(pl.Series([0.5, 2.0]), 7.0).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.t.cdf(pl.Series([1, 2]), 7.0).to_list() == [
            rl.t.cdf(1.0, 7.0), rl.t.cdf(2.0, 7.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "df": [1.0, 5.0], "scale": [1.0, 2.0]})
        assert rl.t.cdf(frame["x"], frame["df"], 0.0, frame["scale"]).to_list() == [
            rl.t.cdf(0.5, 1.0, 0.0, 1.0), rl.t.cdf(2.0, 5.0, 0.0, 2.0)
        ]

        # `cdf` and `sf` are complements row by row, and the distribution is symmetric
        # about `loc`, so `cdf(loc - z) == sf(loc + z)`
        xs = pl.Series([-3.0, -0.5, 0.0, 0.5, 3.0])
        assert rl.t.cdf(xs, 7.0).to_list() == pytest.approx(
            [1.0 - s for s in rl.t.sf(xs, 7.0).to_list()], abs=abs_thresh, rel=rel_thresh)
        assert rl.t.cdf(-xs, 7.0).to_list() == pytest.approx(
            rl.t.sf(xs, 7.0).to_list(), abs=abs_thresh, rel=rel_thresh)

        # Input Violations
        assert rl.t.cdf(pl.Series([2.0, None]), 7.0).to_list()[1] is None
        assert rl.t.cdf(2.0, pl.Series([7.0, None])).to_list()[1] is None
        assert rl.t.cdf(2.0, 7.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.t.cdf(2.0, 7.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.cdf(pl.Series([None, None]), 7.0).to_list())
        assert rl.t.cdf(pl.Series([2.0, float("inf")]), 7.0).to_list()[1] is None      # x not finite
        assert rl.t.cdf(pl.Series([2.0, float("-inf")]), 7.0).to_list()[1] is None     # x not finite
        assert rl.t.cdf(pl.Series([2.0, float("nan")]), 7.0).to_list()[1] is None      # x not finite
        assert rl.t.cdf(2.0, pl.Series([7.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.t.cdf(2.0, pl.Series([7.0, -1.0])).to_list()[1] is None              # df <= 0
        assert rl.t.cdf(2.0, pl.Series([7.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.t.cdf(2.0, 7.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.t.cdf(2.0, 7.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.t.cdf(2.0, 7.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert rl.t.cdf(2.0, 7.0, 0.0, pl.Series([float("inf")])).to_list() == [
            rl.t.cdf(2.0, 7.0, 0.0, float("inf"))
        ]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.cdf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.cdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.cdf(0.5, 1.0, 0.0, 1.0), rl.t.cdf(2.0, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.cdf("x", "df", "loc", "scale"))
        assert out.columns == ["x", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.cdf(pl.col("x"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [-1.0, 2.0]})
            .select(result = expr.stats.t.cdf("x", 7.0))
            .collect())["result"].to_list() == [rl.t.cdf(-1.0, 7.0), rl.t.cdf(2.0, 7.0)]

        # `cdf` and `sf` are complements inside a single query
        out = (pl.LazyFrame({"x": [-2.0, 0.0, 2.0]})
            .select(c = expr.stats.t.cdf("x", 7.0), s = expr.stats.t.sf("x", 7.0))
            .collect())
        assert out["c"].to_list() == pytest.approx(
            [1.0 - s for s in out["s"].to_list()], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.t.cdf("x", 7.0))
            .collect())["result"].to_list() == [rl.t.cdf(0.5, 7.0), None, None, None]
        assert (pl.LazyFrame({"df": [7.0, 0.0, -1.0, None]})
            .select(result = expr.stats.t.cdf(2.0, "df"))
            .collect())["result"].to_list() == [rl.t.cdf(2.0, 7.0), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan"), None]})
            .select(result = expr.stats.t.cdf(2.0, 7.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.cdf(2.0, 7.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.t.cdf("x", 4.5, 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- T.SF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTSF:
    def test_01(self):
        xs     = np.array([0.0, 0.5, -1.0, -1.2345,  0.5, 3.0, 6.0, 5.0,  7.0, -3.0, 0.0,  0.0,  0.0,  0.0, 100.0, -100.0])
        dfs    = np.array([2.0, 7.0, 20.3,  6789.0, 20.0, 2.5, 10.0, 1.5, 0.25, 100.0, 5.0,  5.0, 10.3, 85.7,  25.0,   25.0])
        locs   = np.array([0.0, 5.0, -2.5,     0.0,  0.0, 0.0,  0.0, 5.0,  5.0,  -5.0, 0.0,  0.0,  0.0,  0.0,   0.0,    0.0])
        scales = np.array([1.0,10.0,  7.5,     1.0,  1.0, 1.0,  1.0, 1.0,  2.0,   2.0, 100.0, 0.01, 1e-6, 1e6,   1.0,    1.0])
        outs = np.array([rl.t.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.sf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.sf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, -1e10, 100.0, -100.0, 0.0,   0.0,  0.0,   0.0, 1e6,          0.0])
        dfs    = np.array([25.0,  25.0,  25.0,   25.0,  5.0,   5.0, 10.3, 85.7, 1e6,          1.0])
        locs   = np.array([ 0.0,   0.0,   0.0,    0.0,  0.0,   0.0,  0.0,  0.0, 0.0,          0.0])
        scales = np.array([ 1.0,   1.0,   1.0,    1.0, 100.0, 0.01, 1e-6,  1e6, 1.0, float('inf')])
        outs = np.array([rl.t.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.sf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.sf(-1.2345, 6789.0) == pytest.approx(1.0 - rl.t.sf(1.2345, 6789.0), abs=abs_thresh, rel=rel_thresh)
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.sf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.sf(0.0, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.sf(0.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.sf(0.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.t.sf(pl.Series([0.5, 2.0]), 7.0).to_list() == [
            rl.t.sf(0.5, 7.0), rl.t.sf(2.0, 7.0)
        ]
        assert rl.t.sf(2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.t.sf(2.0, 1.0), rl.t.sf(2.0, 5.0)
        ]
        assert rl.t.sf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]),
                       pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.t.sf(0.5, 1.0, 0.0, 1.0), rl.t.sf(2.0, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.sf(pl.Series([0.5, 2.0]), pl.Series([7.0])).to_list() == [
            rl.t.sf(0.5, 7.0), rl.t.sf(2.0, 7.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.sf(pl.Series("x", [0.5, 2.0]), 7.0).name == "x"
        assert rl.t.sf(2.0, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.t.sf(pl.Series([0.5, 2.0]), 7.0).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.t.sf(pl.Series([1, 2]), 7.0).to_list() == [
            rl.t.sf(1.0, 7.0), rl.t.sf(2.0, 7.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "df": [1.0, 5.0], "scale": [1.0, 2.0]})
        assert rl.t.sf(frame["x"], frame["df"], 0.0, frame["scale"]).to_list() == [
            rl.t.sf(0.5, 1.0, 0.0, 1.0), rl.t.sf(2.0, 5.0, 0.0, 2.0)
        ]

        # The survival function is symmetric: sf(loc + z) == cdf(loc - z)
        xs = pl.Series([-3.0, -0.5, 0.0, 0.5, 3.0])
        assert rl.t.sf(xs, 7.0).to_list() == pytest.approx(
            rl.t.cdf(-xs, 7.0).to_list(), abs=abs_thresh, rel=rel_thresh)

        # Input Violations
        assert rl.t.sf(pl.Series([2.0, None]), 7.0).to_list()[1] is None
        assert rl.t.sf(2.0, pl.Series([7.0, None])).to_list()[1] is None
        assert rl.t.sf(2.0, 7.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.t.sf(2.0, 7.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.sf(pl.Series([None, None]), 7.0).to_list())
        assert rl.t.sf(pl.Series([2.0, float("inf")]), 7.0).to_list()[1] is None      # x not finite
        assert rl.t.sf(pl.Series([2.0, float("-inf")]), 7.0).to_list()[1] is None     # x not finite
        assert rl.t.sf(pl.Series([2.0, float("nan")]), 7.0).to_list()[1] is None      # x not finite
        assert rl.t.sf(2.0, pl.Series([7.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.t.sf(2.0, pl.Series([7.0, -1.0])).to_list()[1] is None              # df <= 0
        assert rl.t.sf(2.0, pl.Series([7.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.t.sf(2.0, 7.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.t.sf(2.0, 7.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.t.sf(2.0, 7.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.sf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.sf(pl.Series([0.5, 2.0, 7.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.sf(0.5, 1.0, 0.0, 1.0), rl.t.sf(2.0, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.sf("x", "df", "loc", "scale"))
        assert out.columns == ["x", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.sf(pl.col("x"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [-1.0, 2.0]})
            .select(result = expr.stats.t.sf("x", 7.0))
            .collect())["result"].to_list() == [rl.t.sf(-1.0, 7.0), rl.t.sf(2.0, 7.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.t.sf("x", 7.0))
            .collect())["result"].to_list() == [rl.t.sf(0.5, 7.0), None, None, None]
        assert (pl.LazyFrame({"df": [7.0, 0.0, -1.0, None]})
            .select(result = expr.stats.t.sf(2.0, "df"))
            .collect())["result"].to_list() == [rl.t.sf(2.0, 7.0), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan"), None]})
            .select(result = expr.stats.t.sf(2.0, 7.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.sf(2.0, 7.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 - 10.0 for i in range(200)]}) \
            .select(result = expr.stats.t.sf("x", 4.5, 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- T.PPF(q, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTPPF:
    def test_01(self):
        qs     = np.array([0.5, 0.5, 0.8413447460685429, 0.15865525393145707, 0.5, 0.8413447460685429, 0.9772498680518208, 0.5, 0.5, 0.8413447460685429, 0.15865525393145707, 0.5, 0.5, 0.5, 0.5, 0.5, 0.15865525393145707, 0.5, 0.15865525393145707])
        dfs    = np.array([1, 2, 5, 4.5, 10, 3.5, 5, 20, 25, 15, 15, 100, 0.05, 0.05, 0.01, 0.01, 5.15, 30, 5.15])
        locs   = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 100, 0, 0, 1000, -1000, 10, -10, -10])
        scales = np.array([1, 1, 1, 1, 1, 1, 1, 2, 0.5, 2, 2, 10, 1e-6, 1e6, 100, 100, 2, 1, 2])
        outs = np.array([rl.t.ppf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.t.ppf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.ppf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.t.ppf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([1e-6, 1 - 1e-6, 0.00001, 0.99999, 0.0001,   0.5, 0.9999, 0.5+1e-9, 0.5+1e-9])
        dfs    = np.array([ 5.0,      5.0,    10.0,    10.0,    0.05, 100.0,   1e6, 1, 2])
        locs   = np.array([ 0.0,      0.0,     0.0,     0.0,  1000.0,   0.0,   0.0, 0.0, 0.0])
        scales = np.array([ 1.0,      1.0,     1.0,     1.0,   100.0,   1e6,   1.0, 1.0, 1.0])
        outs = np.array([rl.t.ppf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.t.ppf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.ppf(0.0, 2.0, 0.0, 1.0) == float('-inf')
        assert rl.t.ppf(1.0, 2.0, 0.0, 1.0) == float('inf')
        assert rl.t.ppf(0.9999, 0.01, -1000.0, 100.0) == float('inf')
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.ppf(q, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.ppf(0.5, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.ppf(0.5, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.ppf(0.5, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.t.ppf(pl.Series([0.25, 0.75]), 7.0).to_list() == [
            rl.t.ppf(0.25, 7.0), rl.t.ppf(0.75, 7.0)
        ]
        assert rl.t.ppf(0.75, pl.Series([1.0, 5.0])).to_list() == [
            rl.t.ppf(0.75, 1.0), rl.t.ppf(0.75, 5.0)
        ]
        assert rl.t.ppf(pl.Series([0.25, 0.75]), pl.Series([1.0, 5.0]),
                        pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.t.ppf(0.25, 1.0, 0.0, 1.0), rl.t.ppf(0.75, 5.0, -1.0, 2.0)
        ]

        # `df = 1` and `df = 2` take exact closed forms, everything else inverts the
        # incomplete beta - all three branches must survive the Series route
        assert rl.t.ppf(0.75, pl.Series([1.0, 2.0, 7.0])).to_list() == [
            rl.t.ppf(0.75, 1.0), rl.t.ppf(0.75, 2.0), rl.t.ppf(0.75, 7.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.ppf(pl.Series([0.25, 0.75]), pl.Series([7.0])).to_list() == [
            rl.t.ppf(0.25, 7.0), rl.t.ppf(0.75, 7.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.ppf(pl.Series("q", [0.25, 0.75]), 7.0).name == "q"
        assert rl.t.ppf(0.75, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.t.ppf(pl.Series([0.25, 0.75]), 7.0).dtype == pl.Float64

        # `ppf` inverts `cdf` row by row, and `ppf(0.5)` is `loc`
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.t.cdf(rl.t.ppf(qs, 7.0, 1.0, 2.0), 7.0, 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)
        assert rl.t.ppf(0.5, pl.Series([1.0, 5.0]), 3.0).to_list() == [3.0, 3.0]

        # The tails are the signed infinities, which is why the output is Float64
        out = rl.t.ppf(pl.Series([0.0, 1.0]), 7.0).to_list()
        assert out[0] == float("-inf") and out[1] == float("inf")

        # Input Violations
        assert rl.t.ppf(pl.Series([0.5, None]), 7.0).to_list()[1] is None
        assert rl.t.ppf(0.5, pl.Series([7.0, None])).to_list()[1] is None
        assert rl.t.ppf(0.5, 7.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.t.ppf(0.5, 7.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.ppf(pl.Series([None, None]), 7.0).to_list())
        assert rl.t.ppf(pl.Series([0.5, 1.5]), 7.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.t.ppf(pl.Series([0.5, -0.5]), 7.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.t.ppf(pl.Series([0.5, float("nan")]), 7.0).to_list()[1] is None      # q not a number
        assert rl.t.ppf(pl.Series([0.5, float("inf")]), 7.0).to_list()[1] is None      # q not finite
        assert rl.t.ppf(0.5, pl.Series([7.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.t.ppf(0.5, pl.Series([7.0, -1.0])).to_list()[1] is None              # df <= 0
        assert rl.t.ppf(0.5, pl.Series([7.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.t.ppf(0.5, 7.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.t.ppf(0.5, 7.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.t.ppf(0.5, 7.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the quantile diverges
        out = rl.t.ppf(pl.Series([0.25, 0.75]), 7.0, 0.0, float("inf")).to_list()
        assert out[0] == float("-inf") and out[1] == float("inf")

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.ppf(1.5, 7.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.ppf(pl.Series([0.25, 0.5, 0.75]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"q": [0.25, 0.75], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.ppf(0.25, 1.0, 0.0, 1.0), rl.t.ppf(0.75, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.ppf("q", "df", "loc", "scale"))
        assert out.columns == ["q", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.ppf(pl.col("q"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # All three `df` branches inside a single query
        assert (pl.LazyFrame({"df": [1.0, 2.0, 7.0]})
            .select(result = expr.stats.t.ppf(0.75, "df"))
            .collect())["result"].to_list() == [
                rl.t.ppf(0.75, 1.0), rl.t.ppf(0.75, 2.0), rl.t.ppf(0.75, 7.0)]

        # `ppf` and `cdf` are inverses inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(r = expr.stats.t.cdf(expr.stats.t.ppf("q", 7.0), 7.0), q = pl.col("q"))
            .collect())
        assert out["r"].to_list() == pytest.approx(
            out["q"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # q = 0 and q = 1 give the signed infinities, the case a bounded output dtype
        # would break on
        out = (pl.LazyFrame({"q": [0.0, 1.0]})
            .select(result = expr.stats.t.ppf("q", 7.0))
            .collect())["result"].to_list()
        assert out[0] == float("-inf") and out[1] == float("inf")

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, 1.5, -0.5, float("nan"), None]})
            .select(result = expr.stats.t.ppf("q", 7.0))
            .collect())["result"].to_list() == [rl.t.ppf(0.5, 7.0), None, None, None, None]
        assert (pl.LazyFrame({"df": [7.0, 0.0, -1.0, None]})
            .select(result = expr.stats.t.ppf(0.5, "df"))
            .collect())["result"].to_list() == [rl.t.ppf(0.5, 7.0), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan"), None]})
            .select(result = expr.stats.t.ppf(0.5, 7.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.ppf(0.5, 7.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 200 for i in range(1, 200)]}) \
            .select(result = expr.stats.t.ppf("q", 4.5, 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- T.ISF(q, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTISF:
    def test_01(self):
        qs     = np.array([0.5, 0.05, 0.95, 0.01, 0.5,  0.025, 0.5, 0.1,  0.9,  0.5,  0.5,   0.975, 0.3, 0.005, 0.7])
        dfs    = np.array([2.0, 1.0,  3.0,  10.0, 3.0,  4.0,   2.5, 7.7,  0.5,  20.0, 100.0, 2.0,   5.0, 15.0,  1.0])
        locs   = np.array([0.0, 0.0,  0.0,  0.0,  1.0,  0.0,   0.0, 0.0,  0.0,  0.0,  0.0,   5.0,   0.5, 0.0,  -10.0])
        scales = np.array([1.0, 1.0,  1.0,  1.0,  2.0,  0.5,   1.0, 1.0,  3.0,  1.0,  1.0,   2.0,   1.7, 4.0,   2.0])
        outs = np.array([rl.t.isf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.t.isf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(404)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.isf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.t.isf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([1 - 1e-6, 1e-6, 0.99999, 0.00001, 0.9999,   0.5, 0.0001, 0.5+1e-9, 0.5+1e-9])
        dfs    = np.array([ 5.0,      5.0,    10.0,    10.0,    0.05, 100.0,   1e6, 1, 2])
        locs   = np.array([ 0.0,      0.0,     0.0,     0.0,  1000.0,   0.0,   0.0, 0.0, 0.0])
        scales = np.array([ 1.0,      1.0,     1.0,     1.0,   100.0,   1e6,   1.0, 1.0, 1.0])
        outs = np.array([rl.t.isf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.t.isf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Round-trip against the SF: S(S^{-1}(q)) = q
        for q, df in [(0.3, 4.0), (0.05, 10.0), (0.001, 2.0), (0.7, 0.5)]:
            assert rl.t.sf(rl.t.isf(q, df), df) == pytest.approx(q, abs=abs_thresh, rel=rel_thresh)
        # Far upper tail: ISF keeps full precision where PPF(1 - q) would lose it
        assert rl.t.isf(1e-12, 3.0) == pytest.approx(sc.t.isf(1e-12, 3.0), abs=abs_thresh, rel=rel_thresh)
        # Complement relationship with the percent-point function: S^{-1}(q) = F^{-1}(1 - q)
        assert rl.t.isf(0.1, 4.0) == pytest.approx(rl.t.ppf(0.9, 4.0), abs=abs_thresh, rel=rel_thresh)
        # Symmetry about loc: S^{-1}(q) and S^{-1}(1 - q) are mirror images
        assert rl.t.isf(0.25, 7.0, 3.0, 2.0) == pytest.approx(2.0 * 3.0 - rl.t.isf(0.75, 7.0, 3.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Boundaries of the probability range (support is the whole real line)
        assert rl.t.isf(0.5, 3.0, 5.0, 2.0) == 5.0
        assert rl.t.isf(0.0, 3.0) == float('inf')
        assert rl.t.isf(1.0, 3.0) == float('-inf')
        # Far tail overflows f64 for a heavy-tailed, small-df law
        assert rl.t.isf(0.0001, 0.01, -1000.0, 100.0) == float('inf')
        # Degenerate scale = +inf pushes each tail to its infinite bound
        assert rl.t.isf(0.3, 3.0, 0.0, float('inf')) == float('inf')
        assert rl.t.isf(0.7, 3.0, 0.0, float('inf')) == float('-inf')
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.isf(q, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.isf(0.5, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.isf(0.5, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.isf(0.5, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.t.isf(pl.Series([0.25, 0.75]), 7.0).to_list() == [
            rl.t.isf(0.25, 7.0), rl.t.isf(0.75, 7.0)
        ]
        assert rl.t.isf(0.25, pl.Series([1.0, 5.0])).to_list() == [
            rl.t.isf(0.25, 1.0), rl.t.isf(0.25, 5.0)
        ]
        assert rl.t.isf(pl.Series([0.25, 0.75]), pl.Series([1.0, 5.0]),
                        pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.t.isf(0.25, 1.0, 0.0, 1.0), rl.t.isf(0.75, 5.0, -1.0, 2.0)
        ]

        # All three `df` branches survive the Series route
        assert rl.t.isf(0.25, pl.Series([1.0, 2.0, 7.0])).to_list() == [
            rl.t.isf(0.25, 1.0), rl.t.isf(0.25, 2.0), rl.t.isf(0.25, 7.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.isf(pl.Series([0.25, 0.75]), pl.Series([7.0])).to_list() == [
            rl.t.isf(0.25, 7.0), rl.t.isf(0.75, 7.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.isf(pl.Series("q", [0.25, 0.75]), 7.0).name == "q"
        assert rl.t.isf(0.25, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.t.isf(pl.Series([0.25, 0.75]), 7.0).dtype == pl.Float64

        # `isf` inverts `sf` row by row, and `isf(0.5)` is `loc`
        qs = pl.Series([0.05, 0.25, 0.5, 0.75, 0.95])
        assert rl.t.sf(rl.t.isf(qs, 7.0, 1.0, 2.0), 7.0, 1.0, 2.0).to_list() == \
               pytest.approx(qs.to_list(), abs=abs_thresh, rel=rel_thresh)
        assert rl.t.isf(0.5, pl.Series([1.0, 5.0]), 3.0).to_list() == [3.0, 3.0]

        # `isf(q)` is `ppf(1 - q)`, up to the precision `isf` exists to preserve
        assert rl.t.isf(qs, 7.0).to_list() == pytest.approx(
            rl.t.ppf(1.0 - qs, 7.0).to_list(), abs=abs_thresh, rel=rel_thresh)

        # The tails are the signed infinities, mirrored with respect to `ppf`
        out = rl.t.isf(pl.Series([0.0, 1.0]), 7.0).to_list()
        assert out[0] == float("inf") and out[1] == float("-inf")

        # Input Violations
        assert rl.t.isf(pl.Series([0.5, None]), 7.0).to_list()[1] is None
        assert rl.t.isf(0.5, pl.Series([7.0, None])).to_list()[1] is None
        assert rl.t.isf(0.5, 7.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.t.isf(0.5, 7.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.isf(pl.Series([None, None]), 7.0).to_list())
        assert rl.t.isf(pl.Series([0.5, 1.5]), 7.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.t.isf(pl.Series([0.5, -0.5]), 7.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.t.isf(pl.Series([0.5, float("nan")]), 7.0).to_list()[1] is None      # q not a number
        assert rl.t.isf(pl.Series([0.5, float("inf")]), 7.0).to_list()[1] is None      # q not finite
        assert rl.t.isf(0.5, pl.Series([7.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.t.isf(0.5, pl.Series([7.0, -1.0])).to_list()[1] is None              # df <= 0
        assert rl.t.isf(0.5, pl.Series([7.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.t.isf(0.5, 7.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.t.isf(0.5, 7.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.t.isf(0.5, 7.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the quantile diverges
        out = rl.t.isf(pl.Series([0.25, 0.75]), 7.0, 0.0, float("inf")).to_list()
        assert out[0] == float("inf") and out[1] == float("-inf")

        # Tiny survival probabilities keep their digits through the Series path, which
        # is the whole reason `isf` exists next to `ppf`
        assert rl.t.isf(pl.Series([1e-12]), 7.0).to_list() == [rl.t.isf(1e-12, 7.0)]

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.isf(1.5, 7.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.isf(pl.Series([0.25, 0.5, 0.75]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"q": [0.25, 0.75], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.isf(0.25, 1.0, 0.0, 1.0), rl.t.isf(0.75, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.isf("q", "df", "loc", "scale"))
        assert out.columns == ["q", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.isf(pl.col("q"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # All three `df` branches inside a single query
        assert (pl.LazyFrame({"df": [1.0, 2.0, 7.0]})
            .select(result = expr.stats.t.isf(0.25, "df"))
            .collect())["result"].to_list() == [
                rl.t.isf(0.25, 1.0), rl.t.isf(0.25, 2.0), rl.t.isf(0.25, 7.0)]

        # `isf` and `ppf` are reflections inside a single query
        out = (pl.LazyFrame({"q": [0.05, 0.25, 0.5, 0.75, 0.95]})
            .select(i = expr.stats.t.isf("q", 7.0),
                    p = expr.stats.t.ppf(1.0 - pl.col("q"), 7.0))
            .collect())
        assert out["i"].to_list() == pytest.approx(
            out["p"].to_list(), abs=abs_thresh, rel=rel_thresh)

        # q = 0 and q = 1 give the signed infinities
        out = (pl.LazyFrame({"q": [0.0, 1.0]})
            .select(result = expr.stats.t.isf("q", 7.0))
            .collect())["result"].to_list()
        assert out[0] == float("inf") and out[1] == float("-inf")

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"q": [0.5, 1.5, -0.5, float("nan"), None]})
            .select(result = expr.stats.t.isf("q", 7.0))
            .collect())["result"].to_list() == [rl.t.isf(0.5, 7.0), None, None, None, None]
        assert (pl.LazyFrame({"df": [7.0, 0.0, -1.0, None]})
            .select(result = expr.stats.t.isf(0.5, "df"))
            .collect())["result"].to_list() == [rl.t.isf(0.5, 7.0), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan"), None]})
            .select(result = expr.stats.t.isf(0.5, 7.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.isf(0.5, 7.0), None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 200 for i in range(1, 200)]}) \
            .select(result = expr.stats.t.isf("q", 4.5, 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- T.MEDIAN(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTMedian:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,  5.0, 10.0,   30.0, 100.0])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0, 0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,  1.0,   10.0, 1e-6,  1e6,   2.1])
        outs = np.array([rl.t.median(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.median(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(909)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.median(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.median(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        dfs    = np.array([ 5.0,   5.0,  0.5, 100.0, 2.0,     3.0])
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.t.median(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.median(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.median(5.0, 0.0, float('inf')) == 0.0
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.median(df, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.median(5.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.median(5.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.t.median(pl.Series([1.0, 5.0])).to_list() == [
            rl.t.median(1.0), rl.t.median(5.0)
        ]
        assert rl.t.median(pl.Series([1.0, 5.0]), pl.Series([0.0, -1.0]),
                           pl.Series([1.0, 2.0])).to_list() == [
            rl.t.median(1.0, 0.0, 1.0), rl.t.median(5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.median(pl.Series([1.0, 5.0]), pl.Series([2.0])).to_list() == [
            rl.t.median(1.0, 2.0), rl.t.median(5.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.median(pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.t.median(5.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.t.median(pl.Series([1.0, 5.0])).dtype == pl.Float64

        # By symmetry the median is `loc` for every `df`, and it is `ppf(0.5)`
        assert rl.t.median(pl.Series([0.5, 1.0, 5.0]), 2.0, 3.0).to_list() == [2.0, 2.0, 2.0]
        assert rl.t.median(pl.Series([1.0, 5.0]), 2.0, 3.0).to_list() == \
               rl.t.ppf(0.5, pl.Series([1.0, 5.0]), 2.0, 3.0).to_list()

        # Input Violations
        assert rl.t.median(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.t.median(5.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.t.median(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.median(pl.Series([None, None])).to_list())
        assert rl.t.median(pl.Series([5.0, 0.0])).to_list()[1] is None                # df <= 0
        assert rl.t.median(pl.Series([5.0, -1.0])).to_list()[1] is None               # df <= 0
        assert rl.t.median(pl.Series([5.0, float("inf")])).to_list()[1] is None       # df not finite
        assert rl.t.median(pl.Series([5.0, float("nan")])).to_list()[1] is None       # df not finite
        assert rl.t.median(5.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.t.median(5.0, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.t.median(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.t.median(5.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.t.median(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.median(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.median(pl.Series([1.0, 5.0, 9.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.median(1.0, 0.0, 1.0), rl.t.median(5.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.median("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.median(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression agrees with `ppf(0.5)` inside a single query
        out = (pl.LazyFrame({"df": [0.5, 1.0, 5.0, 20.0]})
            .select(m = expr.stats.t.median("df", 2.0), p = expr.stats.t.ppf(0.5, "df", 2.0))
            .collect())
        assert out["m"].to_list() == out["p"].to_list()

        # ... including for `df <= 1`, where the mean does not exist but the median does
        assert out["m"].to_list() == [2.0, 2.0, 2.0, 2.0]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(result = expr.stats.t.median("df"))
            .collect())["result"].to_list() == [rl.t.median(5.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, -1.0, None]})
            .select(result = expr.stats.t.median(5.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.median(5.0), None, None]

#-----------------------------------------------------------------------------#
# ---- T.MEAN(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTMean:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,  5.0, 10.0,   30.0, 100.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, -10.0, 1000.0, 0.0,  0.0,   3.7])
        scales = np.array([2.0,  1.0, 2.0,  0.5,  1.0,   10.0, 1e-6,  1e6,   2.1])
        outs = np.array([rl.t.mean(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = np.where(dfs > 1.0, sc.t.mean(dfs, locs, scales), np.nan)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
 
    def test_02(self):
        rng    = np.random.RandomState(1010)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.mean(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = np.where(dfs > 1.0, sc.t.mean(dfs, locs, scales), np.nan)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
 
    def test_03(self):
        dfs    = np.array([ 5.0,   5.0,  2.0, 100.0, 0.5,    1.0])
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.t.mean(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = np.where(dfs > 1.0, sc.t.mean(dfs, locs, scales), np.nan)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
        assert rl.t.mean(5.0, 0.0, float('inf')) == 0.0
        assert np.isnan(rl.t.mean(1.0, 3.0))
        assert np.isnan(rl.t.mean(0.5, -7.0))
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.mean(df, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.mean(5.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.mean(5.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.t.mean(pl.Series([5.0, 10.0])).to_list() == [
            rl.t.mean(5.0), rl.t.mean(10.0)
        ]
        assert rl.t.mean(pl.Series([5.0, 10.0]), pl.Series([0.0, -1.0]),
                         pl.Series([1.0, 2.0])).to_list() == [
            rl.t.mean(5.0, 0.0, 1.0), rl.t.mean(10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.mean(pl.Series([5.0, 10.0]), pl.Series([2.0])).to_list() == [
            rl.t.mean(5.0, 2.0), rl.t.mean(10.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.mean(pl.Series("df", [5.0, 10.0])).name == "df"
        assert rl.t.mean(5.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.t.mean(pl.Series([5.0, 10.0])).dtype == pl.Float64

        # `df > 1` gives `loc`; `df <= 1` has no mean, and NaN is a value, not a
        # violation, so the row is NaN rather than null
        out = rl.t.mean(pl.Series([0.5, 1.0, 1.5, 5.0]), 3.0).to_list()
        assert math.isnan(out[0]) and math.isnan(out[1])
        assert out[2] == 3.0 and out[3] == 3.0

        # Input Violations
        assert rl.t.mean(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.t.mean(5.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.t.mean(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.mean(pl.Series([None, None])).to_list())
        assert rl.t.mean(pl.Series([5.0, 0.0])).to_list()[1] is None                # df <= 0
        assert rl.t.mean(pl.Series([5.0, -1.0])).to_list()[1] is None               # df <= 0
        assert rl.t.mean(pl.Series([5.0, float("inf")])).to_list()[1] is None       # df not finite
        assert rl.t.mean(pl.Series([5.0, float("nan")])).to_list()[1] is None       # df not finite
        assert rl.t.mean(5.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.t.mean(5.0, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.t.mean(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.t.mean(5.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.t.mean(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # A non-finite `loc` is rejected here, unlike in `var` / `std`, which never
        # look at `loc` at all
        assert rl.t.mean(5.0, pl.Series([0.0, float("inf")])).to_list()[1] is None
        assert rl.t.var(5.0, pl.Series([0.0, float("inf")])).to_list()[1] is not None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.mean(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.mean(pl.Series([1.0, 5.0, 9.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"df": [5.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.mean(5.0, 0.0, 1.0), rl.t.mean(10.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.mean("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.mean(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `df <= 1` gives NaN, not null: the row is a value the query keeps
        out = (pl.LazyFrame({"df": [0.5, 1.0, 1.5, 5.0]})
            .select(result = expr.stats.t.mean("df", 3.0))
            .collect())["result"].to_list()
        assert math.isnan(out[0]) and math.isnan(out[1])
        assert out[2] == 3.0 and out[3] == 3.0

        # Where the mean exists it coincides with the median, inside a single query
        out = (pl.LazyFrame({"df": [1.5, 5.0, 20.0]})
            .select(m = expr.stats.t.mean("df", 2.0), d = expr.stats.t.median("df", 2.0))
            .collect())
        assert out["m"].to_list() == out["d"].to_list()

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(result = expr.stats.t.mean("df"))
            .collect())["result"].to_list() == [rl.t.mean(5.0), None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.t.mean(5.0, "loc"))
            .collect())["result"].to_list() == [rl.t.mean(5.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, -1.0, None]})
            .select(result = expr.stats.t.mean(5.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.mean(5.0), None, None]

#-----------------------------------------------------------------------------#
# ---- T.VAR(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTVar:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,  3.0,  5.0, 10.0, 30.0, 100.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, 1.0,  0.0, -4.0,  2.0,  0.0,  10.0])
        scales = np.array([2.0,  1.0, 3.0,  0.5, 2.0,  1.0,  1.5,  4.0,  0.1, 100.0])
        outs = np.array([rl.t.var(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.var(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
 
    def test_02(self):
        rng    = np.random.RandomState(1111)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.var(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.var(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        dfs    = np.array([ 3.0,    3.0,   5.0, 50.0,  2.5,    2.5])
        locs   = np.array([ 0.0,    0.0,   0.0,  0.0,  1e10, -1e10])
        scales = np.array([1e-150, 1e150,  1.0,  1.0,   1.0,   1.0])
        outs = np.array([rl.t.var(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.var(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.var(5.0, 0.0, float('inf')) == float('inf')
        assert rl.t.var(1.5) == float('inf')
        assert rl.t.var(2.0) == float('inf')
        assert np.isnan(rl.t.var(1.0))
        assert np.isnan(rl.t.var(0.5))
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.var(df, 0.0, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.var(5.0, 0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.t.var(pl.Series([5.0, 10.0])).to_list() == [
            rl.t.var(5.0), rl.t.var(10.0)
        ]
        assert rl.t.var(pl.Series([5.0, 10.0]), pl.Series([0.0, -1.0]),
                        pl.Series([1.0, 2.0])).to_list() == [
            rl.t.var(5.0, 0.0, 1.0), rl.t.var(10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.var(pl.Series([5.0, 10.0]), 0.0, pl.Series([2.0])).to_list() == [
            rl.t.var(5.0, 0.0, 2.0), rl.t.var(10.0, 0.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.var(pl.Series("df", [5.0, 10.0])).name == "df"
        assert rl.t.var(5.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.t.var(pl.Series([5.0, 10.0])).dtype == pl.Float64

        # Closed form row by row: Var[X] = scale**2 * df / (df - 2), for df > 2
        assert rl.t.var(pl.Series([5.0, 10.0]), 0.0, 3.0).to_list() == pytest.approx(
            [9.0 * 5.0 / 3.0, 9.0 * 10.0 / 8.0], abs=abs_thresh, rel=rel_thresh)

        # The three regimes are values, not violations: finite for df > 2, +inf for
        # 1 < df <= 2, NaN for df <= 1
        out = rl.t.var(pl.Series([0.5, 1.0, 1.5, 2.0, 5.0])).to_list()
        assert math.isnan(out[0]) and math.isnan(out[1])
        assert out[2] == float("inf") and out[3] == float("inf")
        assert out[4] == pytest.approx(5.0 / 3.0, abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the variance and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert rl.t.var(5.0, pl.Series([0.0, float("inf")])).to_list() == [
            rl.t.var(5.0), rl.t.var(5.0)
        ]

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.t.var(5.0, pl.Series([0.0, None])).to_list()[1] is None

        # Input Violations
        assert rl.t.var(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.t.var(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.var(pl.Series([None, None])).to_list())
        assert rl.t.var(pl.Series([5.0, 0.0])).to_list()[1] is None              # df <= 0
        assert rl.t.var(pl.Series([5.0, -1.0])).to_list()[1] is None             # df <= 0
        assert rl.t.var(pl.Series([5.0, float("inf")])).to_list()[1] is None     # df not finite
        assert rl.t.var(pl.Series([5.0, float("nan")])).to_list()[1] is None     # df not finite
        assert rl.t.var(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None    # scale <= 0
        assert rl.t.var(5.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None   # scale <= 0
        assert rl.t.var(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.t.var(5.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.var(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.var(pl.Series([1.0, 5.0, 9.0]), 0.0, pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"df": [5.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.var(5.0, 0.0, 1.0), rl.t.var(10.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.var("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.var(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0]})
            .select(result = expr.stats.t.var(5.0, "loc"))
            .collect())["result"].to_list() == [rl.t.var(5.0), rl.t.var(5.0)]

        # The three regimes survive the query: NaN and +inf are values, not nulls
        out = (pl.LazyFrame({"df": [0.5, 1.5, 2.0, 5.0]})
            .select(result = expr.stats.t.var("df"))
            .collect())["result"].to_list()
        assert math.isnan(out[0])
        assert out[1] == float("inf") and out[2] == float("inf")
        assert out[3] == pytest.approx(5.0 / 3.0, abs=abs_thresh, rel=rel_thresh)

        # `std` is the square root of `var` inside a single query
        out = (pl.LazyFrame({"df": [3.0, 5.0, 20.0]})
            .select(v = expr.stats.t.var("df", 0.0, 3.0), s = expr.stats.t.std("df", 0.0, 3.0))
            .collect())
        assert out["v"].to_list() == pytest.approx(
            [s ** 2 for s in out["s"].to_list()], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(result = expr.stats.t.var("df"))
            .collect())["result"].to_list() == [rl.t.var(5.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.t.var(5.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.var(5.0), None, None]

#-----------------------------------------------------------------------------#
# ---- T.STD(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTStd:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,  3.0,  5.0, 10.0, 30.0, 100.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, 1.0,  0.0, -4.0,  2.0,  0.0,  10.0])
        scales = np.array([2.0,  1.0, 3.0,  0.5, 2.0,  1.0,  1.5,  4.0,  0.1, 100.0])
        outs = np.array([rl.t.std(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.std(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh, nan_ok=True))
 
    def test_02(self):
        rng    = np.random.RandomState(1212)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.std(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.std(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        dfs    = np.array([ 3.0,    3.0,   5.0, 50.0,  2.5,    2.5])
        locs   = np.array([ 0.0,    0.0,   0.0,  0.0,  1e10, -1e10])
        scales = np.array([1e-300, 1e150,  1.0,  1.0,   1.0,   1.0])
        outs = np.array([rl.t.std(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.t.std(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.std(5.0, 0.0, float('inf')) == float('inf')
        assert rl.t.std(1.5) == float('inf')
        assert rl.t.std(2.0) == float('inf')
        assert np.isnan(rl.t.std(1.0))
        assert np.isnan(rl.t.std(0.5))
        assert rl.t.std(3.0, 0.0, 1e300) == pytest.approx(1e300 * np.sqrt(3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.t.std(7.0, 0.0, 3.0) == pytest.approx(np.sqrt(rl.t.var(7.0, 0.0, 3.0)), abs=abs_thresh, rel=rel_thresh)
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.std(df, 0.0, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.std(5.0, 0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.t.std(pl.Series([5.0, 10.0])).to_list() == [
            rl.t.std(5.0), rl.t.std(10.0)
        ]
        assert rl.t.std(pl.Series([5.0, 10.0]), pl.Series([0.0, -1.0]),
                        pl.Series([1.0, 2.0])).to_list() == [
            rl.t.std(5.0, 0.0, 1.0), rl.t.std(10.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.t.std(pl.Series([5.0, 10.0]), 0.0, pl.Series([2.0])).to_list() == [
            rl.t.std(5.0, 0.0, 2.0), rl.t.std(10.0, 0.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.t.std(pl.Series("df", [5.0, 10.0])).name == "df"
        assert rl.t.std(5.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.t.std(pl.Series([5.0, 10.0])).dtype == pl.Float64

        # `std` is the square root of `var` row by row
        dfs = pl.Series([3.0, 5.0, 20.0])
        assert rl.t.std(dfs, 0.0, 3.0).to_list() == pytest.approx(
            [v ** 0.5 for v in rl.t.var(dfs, 0.0, 3.0).to_list()],
            abs=abs_thresh, rel=rel_thresh)

        # The three regimes are values, not violations
        out = rl.t.std(pl.Series([0.5, 1.0, 1.5, 2.0, 5.0])).to_list()
        assert math.isnan(out[0]) and math.isnan(out[1])
        assert out[2] == float("inf") and out[3] == float("inf")
        assert out[4] == pytest.approx((5.0 / 3.0) ** 0.5, abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the standard deviation and is not validated either
        assert rl.t.std(5.0, pl.Series([0.0, float("inf")])).to_list() == [
            rl.t.std(5.0), rl.t.std(5.0)
        ]
        assert rl.t.std(5.0, pl.Series([0.0, None])).to_list()[1] is None

        # Input Violations
        assert rl.t.std(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.t.std(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.t.std(pl.Series([None, None])).to_list())
        assert rl.t.std(pl.Series([5.0, 0.0])).to_list()[1] is None              # df <= 0
        assert rl.t.std(pl.Series([5.0, -1.0])).to_list()[1] is None             # df <= 0
        assert rl.t.std(pl.Series([5.0, float("inf")])).to_list()[1] is None     # df not finite
        assert rl.t.std(pl.Series([5.0, float("nan")])).to_list()[1] is None     # df not finite
        assert rl.t.std(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None    # scale <= 0
        assert rl.t.std(5.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None   # scale <= 0
        assert rl.t.std(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.t.std(5.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.t.std(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.std(pl.Series([1.0, 5.0, 9.0]), 0.0, pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"df": [5.0, 10.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.t.std(5.0, 0.0, 1.0), rl.t.std(10.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.t.std("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.t.std(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0]})
            .select(result = expr.stats.t.std(5.0, "loc"))
            .collect())["result"].to_list() == [rl.t.std(5.0), rl.t.std(5.0)]

        # The three regimes survive the query
        out = (pl.LazyFrame({"df": [0.5, 1.5, 2.0, 5.0]})
            .select(result = expr.stats.t.std("df"))
            .collect())["result"].to_list()
        assert math.isnan(out[0])
        assert out[1] == float("inf") and out[2] == float("inf")
        assert out[3] == pytest.approx((5.0 / 3.0) ** 0.5, abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(result = expr.stats.t.std("df"))
            .collect())["result"].to_list() == [rl.t.std(5.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.t.std(5.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.t.std(5.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"df": [2.0 + i / 10 for i in range(1, 200)]}) \
            .select(result = expr.stats.t.std("df", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- T.INTERVAL(confidence, df, loc, scale)
#-----------------------------------------------------------------------------#
_LN_F64_MAX = math.log(np.finfo(np.float64).max)   # ~709.7827

def _t_ln_halfwidth(p_tail, df, dps):
    """Return ln|x_std| for lower-tail probability p_tail in (0, 0.5).

    Solves I_y(df/2, 1/2) = 2*p_tail for L = ln(y) (y = df/(x^2+df)) with Newton
    in log-space. scipy only seeds the iteration; the mpmath refinement is what
    guarantees full precision, so accuracy never depends on scipy.
    """
    a, b = mp.mpf(df) / 2, mp.mpf(0.5)
    target = 2 * mp.mpf(p_tail)
    lnB = mp.log(mp.beta(a, b))
    m0 = abs(float(sc.t.ppf(p_tail, df)))
    if math.isfinite(m0) and m0 > 0.0:
        L = mp.log(mp.mpf(df)) - mp.log(mp.mpf(m0) * m0 + mp.mpf(df))
    else:
        L = (mp.log(target) + mp.log(a) + lnB) / a          # deep-tail asymptotic seed
    tol = mp.mpf(10) ** (-dps + 2)
    for _ in range(12):
        y = mp.e**L
        h = mp.betainc(a, b, 0, y, regularized=True) - target
        if abs(h) < tol:
            break
        hp = mp.e**(a * L + (b - 1) * mp.log1p(-y) - lnB)    # dh/dL > 0
        L = L - h / hp
        if L >= 0:                                           # keep y < 1
            L = -mp.mpf('1e-30')
    return 0.5 * (mp.log(mp.mpf(df)) + mp.log1p(-mp.e**L) - L)

def _t_endpoint(ln_m, sign, loc, scale):
    """Round loc + sign*scale*exp(ln_m) to f64; overflow collapses to sign*inf."""
    if float(ln_m + mp.log(mp.mpf(scale))) >= _LN_F64_MAX:
        return math.inf if sign > 0 else -math.inf
    return float(mp.mpf(loc) + mp.mpf(scale) * (sign * mp.e**ln_m))

def t_ppf_exact(q, df, loc=0.0, scale=1.0, dps=40):
    q = float(q)
    if q == 0.5:
        return float(loc)
    if q <= 0.0:
        return -math.inf
    if q >= 1.0:
        return math.inf
    if math.isinf(scale):
        return math.inf if q > 0.5 else -math.inf
    p_tail = q if q < 0.5 else float(1.0 - q)
    sign = -1 if q < 0.5 else 1
    with mp.workdps(dps):
        return _t_endpoint(_t_ln_halfwidth(p_tail, df, dps), sign, loc, scale)

def t_interval_exact(confidence, df, loc=0.0, scale=1.0, dps=40):
    conf = float(confidence)
    if conf <= 0.0:                                          # both tails meet at the median
        return (float(loc), float(loc))
    p_tail = float((1.0 - conf) / 2.0)
    if p_tail <= 0.0 or math.isinf(scale):                  # confidence >= 1, or degenerate scale
        return (-math.inf, math.inf)
    with mp.workdps(dps):
        ln_m = _t_ln_halfwidth(p_tail, df, dps)             # solved once; interval is symmetric
        lower = _t_endpoint(ln_m, -1, loc, scale)
        upper = _t_endpoint(ln_m, 1, loc, scale)
        return (lower, upper)

class TestTInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.99, 0.50, 0.80, 0.95, 0.95, 0.75, 0.95, 0.99, 0.0])
        dfs    = np.array([10.0,  5.0,  3.0, 20.0,  2.5,  1.0,  0.5, 30.0, 15.0,  4.0, 5.0])
        locs   = np.array([ 0.0,  5.0, -3.0,  0.0,  1.0,  0.0,  0.0, -5.0, 10.0, 50.0, 2.0])
        scales = np.array([ 1.0,  2.0,  1.0,  1.0,  0.5,  1.0,  1.0,  2.0,  3.0, 10.0, 3.0])
        outs = np.array([rl.t.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        refs = np.array([t_interval_exact(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.interval(1.0, 5.0, 0.0, 1.0) == sc.t.interval(1.0, 5.0, 0.0, 1.0)
 
    def test_02(self):
        rng    = np.random.RandomState(1313)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.t.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        refs = np.array([t_interval_exact(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        # An endpoint is `loc + scale*x`. When it lands near zero that subtraction cancels -
        # at index 633, 0.058 out of 713.93 - 713.87, an amplification of x24,634 - and even a
        # correctly rounded `x` is then 4.4e-14 out, three quarters of what rel=1e-12 allows.
        assert np.all(outs == pytest.approx(refs, abs=default_abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        confs  = np.array([1e-10,  1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95, 1.0, 0.0])
        dfs    = np.array([  5.0,        5.0,     10.0,     10.0,  5.0,   5.0,  5.0, 2.0, 5.0])
        locs   = np.array([  0.0,        0.0,      0.0,      0.0,  1e6,  -1e6,  0.0, 0.0, 3.0])
        scales = np.array([  1.0,        1.0,      1.0,      1.0, 1e-6,   1e6,  1e6, 1.0, 2.0])
        outs = np.array([rl.t.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        refs = np.array([t_interval_exact(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        
    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.interval(conf, 5.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.interval(0.95, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.interval(0.95, 5.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.t.interval(0.95, 5.0, 0.0, scale)

    def test_08(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.t.interval(0.95, 10.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.t.interval(0.95, pl.Series([5.0, 20.0]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.t.interval(0.95, 5.0)
        assert (lower[1], upper[1]) == rl.t.interval(0.95, 20.0)

        # Both halves carry the broadcast name
        lower, upper = rl.t.interval(0.95, pl.Series("df", [5.0, 20.0]))
        assert lower.name == "df" and upper.name == "df"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.t.interval(pl.Series([0.90, 0.95]), pl.Series([5.0]))
        assert (lower[1], upper[1]) == rl.t.interval(0.95, 5.0)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.t.interval(0.95, 5.0, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.t.interval(0.95, 5.0, 100.0)
        lower, upper = rl.t.interval(0.95, 5.0, 0.0, pl.Series([1.0, 2.0]))
        assert (lower[1], upper[1]) == rl.t.interval(0.95, 5.0, 0.0, 2.0)

        # The interval is symmetric about `loc`, unlike chi2's
        lower, upper = rl.t.interval(0.95, pl.Series([5.0, 20.0]), 3.0)
        assert (3.0 - lower).to_list() == pytest.approx(
            (upper - 3.0).to_list(), abs=abs_thresh, rel=rel_thresh)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.t.interval(confs, 7.0, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.t.ppf(qs, 7.0, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.t.isf(qs, 7.0, 1.0, 2.0).to_list()

        # confidence == 1.0 is the degenerate case: (-inf, +inf), which is why both
        # halves are Float64; confidence == 0.0 collapses both onto `loc`
        lower, upper = rl.t.interval(pl.Series([0.95, 1.0, 0.0]), 5.0, 3.0)
        assert lower.to_list()[1] == float("-inf") and upper.to_list()[1] == float("inf")
        assert lower.to_list()[2] == 3.0 and upper.to_list()[2] == 3.0

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.t.interval(pl.Series([0.95, None]), 5.0),
            rl.t.interval(pl.Series([0.95, 1.5]), 5.0),                # confidence outside [0; 1]
            rl.t.interval(pl.Series([0.95, -0.5]), 5.0),               # confidence outside [0; 1]
            rl.t.interval(pl.Series([0.95, float("nan")]), 5.0),       # confidence not a number
            rl.t.interval(pl.Series([0.95, float("inf")]), 5.0),       # confidence not finite
            rl.t.interval(0.95, pl.Series([5.0, None])),
            rl.t.interval(0.95, pl.Series([5.0, 0.0])),                # df <= 0
            rl.t.interval(0.95, pl.Series([5.0, -1.0])),               # df <= 0
            rl.t.interval(0.95, pl.Series([5.0, float("inf")])),       # df not finite
            rl.t.interval(0.95, 5.0, pl.Series([0.0, float("inf")])),  # loc not finite
            rl.t.interval(0.95, 5.0, 0.0, pl.Series([1.0, 0.0])),      # scale <= 0
            rl.t.interval(0.95, 5.0, 0.0, pl.Series([1.0, float("nan")])),
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.t.interval(1.5, 5.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.t.interval(0.95, pl.Series([5.0, 20.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_09(self):
        data = {"df": [5.0, 20.0]}
        lo_want = [rl.t.interval(0.95, 5.0)[0], rl.t.interval(0.95, 20.0)[0]]
        hi_want = [rl.t.interval(0.95, 5.0)[1], rl.t.interval(0.95, 20.0)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.t.interval(0.95, "df"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.t.interval(0.95, "df"))
            .unnest("ci"))
        assert out.columns == ["df", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.t.interval(0.95, "df").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles - `ppf((1-c)/2)` on the
        # low side and `isf((1-c)/2)` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.t.interval("c", 7.3, 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.t.interval(c, 7.3, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == [rl.t.interval(c, 7.3, 1.0, 2.0)[1] for c in confs]

        # The `df = 1` and `df = 2` closed forms go through the plugin unchanged
        out = (pl.LazyFrame({"df": [1.0, 2.0, 7.0]})
            .select(ci = expr.stats.t.interval(0.95, "df"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.t.interval(0.95, d)[0] for d in [1.0, 2.0, 7.0]]
        assert out["ci"].struct.field("upper").to_list() == [rl.t.interval(0.95, d)[1] for d in [1.0, 2.0, 7.0]]

        # confidence == 1.0 gives (-inf, +inf), the case a bounded output dtype would
        # break on; confidence == 0.0 collapses both halves onto `loc`
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.t.interval("c", 5.0, 4.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == float("-inf")
        assert out["ci"].struct.field("upper").to_list()[0] == float("inf")
        assert out["ci"].struct.field("lower").to_list()[1] == 4.0
        assert out["ci"].struct.field("upper").to_list()[1] == 4.0

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.t.interval("c", 5.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.t.interval(0.95, 5.0)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.t.interval(0.95, 5.0)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(ci = expr.stats.t.interval(0.95, "df"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.t.interval(0.95, 5.0)[0], None, None]
        assert out["ci"].struct.field("upper").to_list() == [rl.t.interval(0.95, 5.0)[1], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.t.interval("c", 4.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()