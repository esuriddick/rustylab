#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import math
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
class TestChi2Examples:
    def test_rvs(self):
        assert rl.chi2.rvs(2, 0, 1, 5, 123).to_list() == [1.8862519642257667, 1.6018285247113024, 2.6254145698532843, 6.86196015992685, 0.5424686099786139]
        assert rl.chi2.rvs(1, random_state = 123).to_list() == [0.6598725385759345]
        assert rl.chi2.rvs(3, 0, 2, random_state = 123).to_list() == [18.22607323872389]

    def test_pdf(self):
        assert rl.chi2.pdf(1.0, 2) == 0.3032653298563167
        assert rl.chi2.pdf(3.0, 4) == 0.16734762011132237
        assert rl.chi2.pdf(5.0, 3, 1.0, 2.0) == 0.10377687435514854
 
    def test_cdf(self):
        assert rl.chi2.cdf(2.0, 2) == 0.6321205588285577
        assert rl.chi2.cdf(3.0, 4) == 0.4421745996289254
        assert rl.chi2.cdf(5.0, 3, 1.0, 2.0) == 0.4275932955291196
 
    def test_sf(self):
        assert rl.chi2.sf(2.0, 2) == 0.36787944117144245
        assert rl.chi2.sf(3.0, 4) == 0.5578254003710745
        assert rl.chi2.sf(5.0, 3, 1.0, 2.0) == 0.5724067044708795
 
    def test_ppf(self):
        assert rl.chi2.ppf(0.5, 2) == 1.3862943611198906
        assert rl.chi2.ppf(0.95, 4) == 9.487729036781156
        assert rl.chi2.ppf(0.5, 3, 1.0, 2.0) == 5.7319477687506835
 
    def test_isf(self):
        assert rl.chi2.isf(0.05, 4) == 9.487729036781158
        assert rl.chi2.isf(1e-12, 3) == 58.91975568320215
        assert rl.chi2.isf(0.5, 3, 1.0, 2.0) == 5.731947768750683
 
    def test_median(self):
        assert rl.chi2.median(2.0) == 1.3862943611198906
        assert rl.chi2.median(4.0) == 3.356693980033321
        assert rl.chi2.median(3.0, 1.0, 2.0) == 5.7319477687506835
 
    def test_mean(self):
        assert rl.chi2.mean(2.0) == 2.0
        assert rl.chi2.mean(4.0) == 4.0
        assert rl.chi2.mean(3.0, 1.0, 2.0) == 7.0
 
    def test_var(self):
        assert rl.chi2.var(2.0) == 4.0
        assert rl.chi2.var(4.0) == 8.0
        assert rl.chi2.var(3.0, 1.0, 2.0) == 24.0
 
    def test_std(self):
        assert rl.chi2.std(2.0) == 2.0
        assert rl.chi2.std(4.0) == 2.8284271247461903
        assert rl.chi2.std(3.0, 1.0, 2.0) == 4.898979485566356
 
    def test_interval(self):
        assert rl.chi2.interval(0.95, 4.0) == (0.4844185570879301, 11.143286781877794)
        assert rl.chi2.interval(0.99, 10.0, 2.0, 1.0) == (4.15585648130464, 27.18817957197117)
        assert rl.chi2.interval(0.90, 3.0, 0.0, 2.0) == (0.7036926354985432, 15.629455806502355)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestChi2PolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [0.5, 2.0, 7.0], "df": [1.0, 3.0, 5.0]})
        out = lf.with_columns(
            pdf      = expr.stats.chi2.pdf("x", "df"),
            cdf      = expr.stats.chi2.cdf("x", "df"),
            sf       = expr.stats.chi2.sf("x", "df"),
            ppf      = expr.stats.chi2.ppf(pl.lit(0.5), "df"),
            isf      = expr.stats.chi2.isf(pl.lit(0.5), "df"),
            median   = expr.stats.chi2.median("df"),
            mean     = expr.stats.chi2.mean("df"),
            var      = expr.stats.chi2.var("df"),
            std      = expr.stats.chi2.std("df"),
            rvs      = expr.stats.chi2.rvs("df", random_state=1),
            interval = expr.stats.chi2.interval(pl.lit(0.95), "df"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- CHI2.RVS(df, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestChi2RVS:
    def test_01(self):
        params = [
            (1.0,    0.0,    1.0,  3,      123),
            (5.0,    0.0,    1.0,  100,    42),
            (2.0,    5.0,    2.0,  5000,   123),
            (10.0,  -2.0,    1.0,  5000,   123),
            (1000.0, 0.0,    1.0,  5000,   123),
            (20.0,   0.0,    4.0,  2000,   123),
            (3.0,    10.0,   0.0,  10,     123),
            (7.0,    2.0,    0.0,  10,     123),
            (2.5,    0.0,    1.0,  5000,   123),
            (0.5,    1.0,    2.0,  5000,   123),
        ]
        for df, loc, scale, size, seed in params:
            out = np.array(rl.chi2.rvs(df, loc, scale, size, seed))
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        dfs    = rng.uniform(0.5, 100.0, 10)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for df, loc, scale, seed in zip(dfs, locs, scales, seeds):
            out1 = rl.chi2.rvs(df, loc, scale, 50, int(seed))
            out2 = rl.chi2.rvs(df, loc, scale, 50, int(seed))
            assert np.array_equal(out1, out2)
 
        for df, loc, scale, seed in zip(dfs, locs, scales, seeds):
            samples = np.array(rl.chi2.rvs(df, loc, scale, n, int(seed)))
            var     = 2 * df * scale ** 2
            mu4     = (3 + 12 / df) * var ** 2
            se_mean = np.sqrt(var / n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + df * scale)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
    def test_03(self):
        params = [
            (1.0,   1e10,   1.0,    1000,   123),
            (1.0,  -1e10,   1.0,    1000,   123),
            (5.0,   0.0,    1e-6,   1000,   123),
            (5.0,   0.0,    1e6,    1000,   123),
            (10.0,  1e6,    1e3,    1000,   123),
            (3.0,   1e10,   0.0,    100,    123),
            (2.0,   0.0,    1.0,    200000, 123),
            (0.25,  0.0,    1.0,    1000,   123),
        ]
        for df, loc, scale, size, seed in params:
            out = np.array(rl.chi2.rvs(df, loc, scale, size, seed))
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.rvs(df, 0, 1, 5)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.rvs(2, loc, 1, 5)
 
    def test_06(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.rvs(2, 0, scale, 5)
 
    def test_07(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.chi2.rvs(2, 0, 1, size)
 
    def test_08(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.chi2.rvs(2, 0, 1, 5, random_state)

    def test_09(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.chi2.rvs(pl.Series([1.0, 2.0]))
        with pytest.raises(Exception):
            rl.chi2.rvs(2.0, pl.Series([0.0, 5.0]))
        with pytest.raises(Exception):
            rl.chi2.rvs(2.0, 0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"df": [4.0] * 7})
            .select(d = expr.stats.chi2.rvs("df", random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        assert all(v > 0.0 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"df": [4.0] * 7})
            .select(d = expr.stats.chi2.rvs("df", random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"df": [4.0] * 200})
            .select(d = expr.stats.chi2.rvs("df", random_state=123))
            .collect())["d"].to_list() != rl.chi2.rvs(4.0, 0.0, 1.0, 200, 123).to_list()

    def test_10(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"df": [4.0] * 100_000})
        e = expr.stats.chi2.rvs("df", random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit 16 identical 62 500-row morsels
        assert a[:62_500] != a[62_500:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        frame = pl.DataFrame({"df": [4.0] * 50}).with_row_index("i")
        f = frame.with_columns(d = expr.stats.chi2.rvs("df", random_state=7, index="i"))
        g = frame.reverse().with_columns(d = expr.stats.chi2.rvs("df", random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

        # `df < 1` takes the boosted `a < 1` branch of `rvs_gamma_at`, which consumes a
        # variable number of words per draw - the row keying has to survive that too
        lf = pl.LazyFrame({"df": [0.5] * 100_000})
        e = expr.stats.chi2.rvs("df", random_state=321)
        assert lf.select(d = e).collect(engine="in-memory")["d"].to_list() == \
               lf.select(d = e).collect(engine="streaming")["d"].to_list()

    def test_11(self):
        # Per-row parameters, including `loc` and `scale`
        out = (pl.LazyFrame({"df": [4.0, 4.0], "loc": [0.0, 100.0], "scale": [1.0, 2.0]})
            .select(d = expr.stats.chi2.rvs("df", "loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert out[0] > 0.0
        assert out[1] > 100.0

        # `scale == 0` is degenerate and `rvs_at` short-circuits it without touching the
        # generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"df": [4.0] * 32})
            .select(d = expr.stats.chi2.rvs("df", 7.0, 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"df": [4.0] * 32})
            .select(d = expr.stats.chi2.rvs("df", 7.0, 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"df": [4.0, None, 0.0, -1.0, float("inf"), float("nan")]})
            .select(d = expr.stats.chi2.rvs("df", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # df <= 0
        assert out[3] is None                      # df <= 0
        assert out[4] is None                      # df not finite
        assert out[5] is None                      # df not finite

        out = (pl.LazyFrame({"scale": [1.0, -1.0, float("inf"), None]})
            .select(d = expr.stats.chi2.rvs(4.0, 0.0, "scale", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # scale < 0
        assert out[2] is None                      # scale not finite
        assert out[3] is None                      # null in

        assert (pl.LazyFrame({"loc": [0.0, float("inf")]})
            .select(d = expr.stats.chi2.rvs(4.0, "loc", random_state=1))
            .collect())["d"].to_list()[1] is None  # loc not finite

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.chi2.rvs(4.0, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        vals = (pl.LazyFrame({"df": [4.0] * n_draws})
            .select(d = expr.stats.chi2.rvs("df", 0.0, 2.0, random_state=2024))
            .collect())["d"]
        var     = 2 * 4.0 * 2.0 ** 2
        mu4     = (3 + 12 / 4.0) * var ** 2
        se_mean = (var / n_draws) ** 0.5
        se_var  = (max(mu4 - var ** 2, 0.0) / n_draws) ** 0.5
        assert abs(vals.mean() - 4.0 * 2.0) < 6 * se_mean
        assert abs(vals.var() - var) < 6 * se_var

    def test_12(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "df": [4.0] * 100})
        d = frame.with_columns(
            d = expr.stats.chi2.rvs("df", random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.chi2.rvs("df", random_state=5)))["df"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.chi2.rvs("df").over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.chi2.rvs("df", random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"df": [4.0] * 100}).with_columns(
            x = expr.stats.chi2.rvs("df", random_state=1),
            y = expr.stats.chi2.rvs("df", random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_13(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"df": [4.0] * 4})
                .select(d = expr.stats.chi2.rvs("df", random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(v > 0.0 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"df": [4.0] * 50})
                .select(d = expr.stats.chi2.rvs("df", random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.chi2.rvs("df", random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- CHI2.PDF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
def _chi2_pdf_ref_scalar(x, df, loc=0.0, scale=1.0):
    """Reference chi-squared pdf at a single point, returned as a Python float.
    """
    x = float(x)
    df = float(df)
    loc = float(loc)
    scale = float(scale)
 
    # Degenerate scale = +inf : the density is 0 everywhere.
    if math.isinf(scale) and scale > 0.0:
        return 0.0
 
    z = (x - loc) / scale
 
    # Below the support: f(x) = 0 for x < loc  (i.e. z < 0).
    if z < 0.0:
        return 0.0
 
    # Lower boundary z = 0 (closed form; z^(k/2-1) is singular there):
    #   +inf for df < 2,  0.5/scale for df == 2,  0 for df > 2.
    if z == 0.0:
        if df < 2.0:
            return math.inf
        elif df == 2.0:
            return 0.5 / scale
        else:
            return 0.0
 
    # Interior z > 0: evaluate the density exactly, then round once.
    with mp.workdps(50):
        a = mp.mpf(df) / 2                       # shape k/2
        zz = mp.mpf(z)
        # Standard chi2(df) density at z:  z^(a-1) e^(-z/2) / (2^a Gamma(a)),
        # then the /scale Jacobian from the loc-scale transform.
        val = (zz ** (a - 1)) * mp.e ** (-zz / 2) \
            / (mp.mpf(2) ** a * mp.gamma(a)) / mp.mpf(scale)
        try:
            return float(val)               # underflow -> 0.0 automatically
        except OverflowError:
            return math.inf                 # overflow (e.g. df<2, z->0+) -> inf
 
 
def chi2_pdf_ref(x, df, loc=0.0, scale=1.0):
    """Vectorized reference. Accepts scalars or array-likes.
     Returns a float for scalar input, else an ndarray of float64.
    """
    xb, dfb, locb, scaleb = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(df, dtype=float),
        np.asarray(loc, dtype=float),
        np.asarray(scale, dtype=float),
    )
    out = np.empty(xb.shape, dtype=np.float64)
    flat = out.ravel()
    for i, (xi, di, li, si) in enumerate(
        zip(xb.ravel(), dfb.ravel(), locb.ravel(), scaleb.ravel())
    ):
        flat[i] = _chi2_pdf_ref_scalar(xi, di, li, si)
    if out.ndim == 0:
        return float(out)
    return out

class TestChi2PDF:
    def test_01(self):
        xs     = np.array([1.0, 3.0, 5.0, 2.0, 0.5, 6.0,  4.0, 0.7, 10.0, -3.0, 0.0, 0.0, 3.3, 50.0, 0.2, 1.44e-97])
        dfs    = np.array([2.0, 4.0, 3.0, 2.5, 1.5, 10.0, 0.5, 7.7, 100.0, 4.0, 2.0, 4.0, 5.0, 20.0, 3.0, 2.0])
        locs   = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0,  0.0, 0.0,  0.0, -5.0, 0.0, 0.0, 0.5,  0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 2.0, 1.0, 1.0, 1.0,  3.0, 1.0,  1.0,  2.0, 5.0, 1.0, 1.7,  4.0, 1.0, 1e-100])
        outs = np.array([rl.chi2.pdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = chi2_pdf_ref(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.pdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = chi2_pdf_ref(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e6,  1e6,  0.0,  1e-300, 200.0, 0.0,  0.0, 1e-3, 1e-4,  0.5, 500.0, 1000.0, 2000.0, 10000.0])
        dfs    = np.array([5.0, 50.0, 3.0,     5.0,   4.0, 2.0, 20.0, 1e-3, 1e-4, 1e-3,  500.0, 1000.0, 2000.0, 10000.0])
        locs   = np.array([0.0,  0.0, 0.0,     0.0,   0.0, 0.0,  0.0,  0.0,  0.0,  0.0,    0.0,    0.0,    0.0,     0.0])
        scales = np.array([1.0,  1.0, 1.0,     1.0,   1.0, 5.0,  1.0,  1.0,  1.0,  1.0,    1.0,    1.0,    1.0,     1.0])
        outs = np.array([rl.chi2.pdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = chi2_pdf_ref(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Below support: f(x) = 0 for x < loc
        assert rl.chi2.pdf(-1.0, 4.0, 0.0, 1.0) == 0.0
        assert rl.chi2.pdf(1.0, 3.0, 2.0, 1.0) == 0.0
        # Lower boundary x = loc: +inf for df < 2, 0.5/scale for df = 2, 0 for df > 2
        assert rl.chi2.pdf(0.0, 1.0) == float('inf')
        assert rl.chi2.pdf(0.0, 0.5) == float('inf')
        assert rl.chi2.pdf(5.0, 1.5, 5.0, 2.0) == float('inf')
        assert rl.chi2.pdf(0.0, 2.0) == pytest.approx(0.5, abs=abs_thresh, rel=rel_thresh)
        assert rl.chi2.pdf(3.0, 2.0, 3.0, 4.0) == pytest.approx(0.5 / 4.0, abs=abs_thresh, rel=rel_thresh)
        assert rl.chi2.pdf(0.0, 3.0) == 0.0
        assert rl.chi2.pdf(2.0, 5.0, 2.0, 1.0) == 0.0
        # Degenerate scale = +inf
        assert rl.chi2.pdf(1.0, 3.0, 0.0, float('inf')) == 0.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.pdf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.pdf(1.0, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.pdf(1.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.pdf(1.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.chi2.pdf(pl.Series([0.5, 2.0]), 3.0).to_list() == [
            rl.chi2.pdf(0.5, 3.0), rl.chi2.pdf(2.0, 3.0)
        ]
        assert rl.chi2.pdf(2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.pdf(2.0, 1.0), rl.chi2.pdf(2.0, 5.0)
        ]
        assert rl.chi2.pdf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.pdf(0.5, 1.0, 0.0, 1.0), rl.chi2.pdf(2.0, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.pdf(pl.Series([0.5, 2.0]), pl.Series([3.0])).to_list() == [
            rl.chi2.pdf(0.5, 3.0), rl.chi2.pdf(2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.pdf(pl.Series("x", [0.5, 2.0]), 3.0).name == "x"
        assert rl.chi2.pdf(2.0, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.pdf(pl.Series([0.5, 2.0]), 3.0).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.chi2.pdf(pl.Series([1, 2]), 3.0).to_list() == [
            rl.chi2.pdf(1.0, 3.0), rl.chi2.pdf(2.0, 3.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "df": [1.0, 5.0], "scale": [1.0, 2.0]})
        assert rl.chi2.pdf(frame["x"], frame["df"], 0.0, frame["scale"]).to_list() == [
            rl.chi2.pdf(0.5, 1.0, 0.0, 1.0), rl.chi2.pdf(2.0, 5.0, 0.0, 2.0)
        ]

        # Input Violations
        assert rl.chi2.pdf(pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.chi2.pdf(2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.chi2.pdf(2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.chi2.pdf(2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.pdf(pl.Series([None, None]), 3.0).to_list())
        assert rl.chi2.pdf(pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # x not finite
        assert rl.chi2.pdf(pl.Series([2.0, float("nan")]), 3.0).to_list()[1] is None      # x not finite
        assert rl.chi2.pdf(2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.chi2.pdf(2.0, pl.Series([3.0, -1.0])).to_list()[1] is None              # df <= 0
        assert rl.chi2.pdf(2.0, pl.Series([3.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.chi2.pdf(2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.chi2.pdf(2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.chi2.pdf(2.0, 3.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.chi2.pdf(2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Below the support is a value, not a violation
        assert rl.chi2.pdf(pl.Series([-1.0, 2.0]), 3.0).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.pdf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.pdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.pdf(0.5, 1.0, 0.0, 1.0), rl.chi2.pdf(2.0, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.pdf("x", "df", "loc", "scale"))
        assert out.columns == ["x", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.pdf(pl.col("x"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.chi2.pdf("x", 3.0))
            .collect())["result"].to_list() == [rl.chi2.pdf(0.5, 3.0), rl.chi2.pdf(2.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.5, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.chi2.pdf("x", 3.0, "loc"))
            .collect())["result"].to_list() == [rl.chi2.pdf(0.5, 3.0), rl.chi2.pdf(2.0, 3.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), None]})
            .select(result = expr.stats.chi2.pdf("x", 3.0))
            .collect())["result"].to_list() == [rl.chi2.pdf(0.5, 3.0), None, None]
        assert (pl.LazyFrame({"df": [3.0, 0.0, -1.0, None]})
            .select(result = expr.stats.chi2.pdf(2.0, "df"))
            .collect())["result"].to_list() == [rl.chi2.pdf(2.0, 3.0), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan")]})
            .select(result = expr.stats.chi2.pdf(2.0, 3.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.chi2.pdf(2.0, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.chi2.pdf("x", 4.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CHI2.CDF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2CDF:
    def test_01(self):
        xs     = np.array([2.0, 3.0, 5.0, 1.0, 4.0, 0.7,  12.0, 0.0, -3.0, 8.0, 3.3, 100.0, 0.2, 6.0,  20.0])
        dfs    = np.array([2.0, 4.0, 3.0, 1.5, 2.5, 7.7,   3.0, 2.0,  4.0, 0.5, 5.0,   2.0, 3.0, 10.0, 20.0])
        locs   = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0,   0.0, 0.0, -5.0, 0.0, 0.5,   0.0, 0.0, 0.0,  0.0])
        scales = np.array([1.0, 1.0, 2.0, 1.0, 1.0, 1.0,   1.0, 5.0,  2.0, 3.0, 1.7,  0.01, 1.0, 4.0,  1.0])
        outs = np.array([rl.chi2.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.chi2.cdf(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.chi2.cdf(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, 1e6,  1e-6, 0.5,  200.0, 0.001, 1e-3, 1e-4, 900.0,  2000.0, 5000.0])
        dfs    = np.array([25.0, 5.0, 100.0, 0.5,    2.5,  50.0, 1e-3, 1e-4, 1000.0, 2000.0, 5000.0])
        locs   = np.array([ 0.0, 0.0,   0.0, 0.0,    0.0,   0.0,  0.0,  0.0,   0.0,     0.0,    0.0])
        scales = np.array([ 1.0, 1e6,   1.0, 1.0,    1.0,   1.0,  1.0,  1.0,   1.0,     1.0,    1.0])
        outs = np.array([rl.chi2.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.chi2.cdf(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Complement relationship with the survival function
        assert rl.chi2.cdf(7.5, 4.0) == pytest.approx(1.0 - rl.chi2.sf(7.5, 4.0), abs=abs_thresh, rel=rel_thresh)
        # At/below the lower support F(x) = 0
        assert rl.chi2.cdf(0.0, 3.0) == 0.0
        assert rl.chi2.cdf(-5.0, 2.0) == 0.0
        assert rl.chi2.cdf(2.0, 5.0, 2.0, 1.0) == 0.0
        # Degenerate scale = +inf collapses to the lower support (z = 0)
        assert rl.chi2.cdf(1.0, 3.0, 0.0, float('inf')) == 0.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.cdf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.cdf(1.0, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.cdf(1.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.cdf(1.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.chi2.cdf(pl.Series([0.5, 2.0]), 3.0).to_list() == [
            rl.chi2.cdf(0.5, 3.0), rl.chi2.cdf(2.0, 3.0)
        ]
        assert rl.chi2.cdf(2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.cdf(2.0, 1.0), rl.chi2.cdf(2.0, 5.0)
        ]
        assert rl.chi2.cdf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.cdf(0.5, 1.0, 0.0, 1.0), rl.chi2.cdf(2.0, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.cdf(pl.Series([0.5, 2.0]), pl.Series([3.0])).to_list() == [
            rl.chi2.cdf(0.5, 3.0), rl.chi2.cdf(2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.cdf(pl.Series("x", [0.5, 2.0]), 3.0).name == "x"
        assert rl.chi2.cdf(2.0, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.cdf(pl.Series([0.5, 2.0]), 3.0).dtype == pl.Float64

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "df": [1.0, 5.0]})
        assert rl.chi2.cdf(frame["x"], frame["df"]).to_list() == [
            rl.chi2.cdf(0.5, 1.0), rl.chi2.cdf(2.0, 5.0)
        ]

        # `cdf` and `sf` still sum to 1 across a Series
        s = pl.Series([0.5, 2.0, 7.0])
        assert (rl.chi2.cdf(s, 4.0) + rl.chi2.sf(s, 4.0)).to_list() == pytest.approx(
            [1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # Input Violations
        assert rl.chi2.cdf(pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.chi2.cdf(2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.chi2.cdf(2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.chi2.cdf(2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.cdf(pl.Series([None, None]), 3.0).to_list())
        assert rl.chi2.cdf(pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # x not finite
        assert rl.chi2.cdf(pl.Series([2.0, float("nan")]), 3.0).to_list()[1] is None      # x not finite
        assert rl.chi2.cdf(2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.chi2.cdf(2.0, pl.Series([3.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.chi2.cdf(2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.chi2.cdf(2.0, 3.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None    # scale <= 0
        assert rl.chi2.cdf(2.0, 3.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the whole mass moves right
        assert rl.chi2.cdf(2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Below the support is a value, not a violation
        assert rl.chi2.cdf(pl.Series([-1.0, 2.0]), 3.0).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.cdf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.cdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.cdf(0.5, 1.0, 0.0, 1.0), rl.chi2.cdf(2.0, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.cdf("x", "df", "loc", "scale"))
        assert out.columns == ["x", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.cdf(pl.col("x"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.chi2.cdf("x", 3.0))
            .collect())["result"].to_list() == [rl.chi2.cdf(0.5, 3.0), rl.chi2.cdf(2.0, 3.0)]

        # `cdf` is non-decreasing along a column
        out = (pl.LazyFrame({"x": [i / 10 for i in range(100)]})
            .select(result = expr.stats.chi2.cdf("x", 4.0))
            .collect())["result"].to_list()
        assert all(b >= a for a, b in zip(out, out[1:]))

        # `cdf + sf == 1` inside a single query
        out = (pl.LazyFrame({"x": [0.5, 2.0, 7.0]})
            .select(total = expr.stats.chi2.cdf("x", 4.0) + expr.stats.chi2.sf("x", 4.0))
            .collect())["total"].to_list()
        assert out == pytest.approx([1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), None]})
            .select(result = expr.stats.chi2.cdf("x", 3.0))
            .collect())["result"].to_list() == [rl.chi2.cdf(0.5, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.chi2.cdf("x", 4.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CHI2.SF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2SF:
    def test_01(self):
        xs     = np.array([2.0, 3.0, 5.0, 1.0, 4.0, 0.7,  12.0, 0.0, -3.0, 8.0, 3.3, 100.0, 0.2, 6.0,  20.0])
        dfs    = np.array([2.0, 4.0, 3.0, 1.5, 2.5, 7.7,   3.0, 2.0,  4.0, 0.5, 5.0,   2.0, 3.0, 10.0, 20.0])
        locs   = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0,   0.0, 0.0, -5.0, 0.0, 0.5,   0.0, 0.0, 0.0,  0.0])
        scales = np.array([1.0, 1.0, 2.0, 1.0, 1.0, 1.0,   1.0, 5.0,  2.0, 3.0, 1.7,  0.01, 1.0, 4.0,  1.0])
        outs = np.array([rl.chi2.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.chi2.sf(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.chi2.sf(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, 1e6,  1e-6, 0.5,  200.0, 0.001, 1e-3, 1e-4, 1100.0, 2000.0, 5000.0])
        dfs    = np.array([25.0, 5.0, 100.0, 0.5,    2.5,  50.0, 1e-3, 1e-4, 1000.0, 2000.0, 5000.0])
        locs   = np.array([ 0.0, 0.0,   0.0, 0.0,    0.0,   0.0,  0.0,  0.0,   0.0,    0.0,     0.0])
        scales = np.array([ 1.0, 1e6,   1.0, 1.0,    1.0,   1.0,  1.0,  1.0,   1.0,    1.0,     1.0])
        outs = np.array([rl.chi2.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.chi2.sf(xs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Complement relationship with the cumulative distribution function
        assert rl.chi2.sf(7.5, 4.0) == pytest.approx(1.0 - rl.chi2.cdf(7.5, 4.0), abs=abs_thresh, rel=rel_thresh)
        # Far upper tail computed directly stays accurate (does not clamp to 0)
        assert rl.chi2.sf(200.0, 4.0) > 0.0
        # At/below the lower support S(x) = 1
        assert rl.chi2.sf(0.0, 3.0) == 1.0
        assert rl.chi2.sf(-5.0, 2.0) == 1.0
        assert rl.chi2.sf(2.0, 5.0, 2.0, 1.0) == 1.0
        # Degenerate scale = +inf collapses to the lower support (z = 0)
        assert rl.chi2.sf(1.0, 3.0, 0.0, float('inf')) == 1.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.sf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.sf(1.0, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.sf(1.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.sf(1.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.chi2.sf(pl.Series([0.5, 2.0]), 3.0).to_list() == [
            rl.chi2.sf(0.5, 3.0), rl.chi2.sf(2.0, 3.0)
        ]
        assert rl.chi2.sf(2.0, pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.sf(2.0, 1.0), rl.chi2.sf(2.0, 5.0)
        ]
        assert rl.chi2.sf(pl.Series([0.5, 2.0]), pl.Series([1.0, 5.0]),
                          pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.sf(0.5, 1.0, 0.0, 1.0), rl.chi2.sf(2.0, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.sf(pl.Series([0.5, 2.0]), pl.Series([3.0])).to_list() == [
            rl.chi2.sf(0.5, 3.0), rl.chi2.sf(2.0, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.sf(pl.Series("x", [0.5, 2.0]), 3.0).name == "x"
        assert rl.chi2.sf(2.0, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.sf(pl.Series([0.5, 2.0]), 3.0).dtype == pl.Float64

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "df": [1.0, 5.0]})
        assert rl.chi2.sf(frame["x"], frame["df"]).to_list() == [
            rl.chi2.sf(0.5, 1.0), rl.chi2.sf(2.0, 5.0)
        ]

        # Input Violations
        assert rl.chi2.sf(pl.Series([2.0, None]), 3.0).to_list()[1] is None
        assert rl.chi2.sf(2.0, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.chi2.sf(2.0, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.chi2.sf(2.0, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.sf(pl.Series([None, None]), 3.0).to_list())
        assert rl.chi2.sf(pl.Series([2.0, float("inf")]), 3.0).to_list()[1] is None      # x not finite
        assert rl.chi2.sf(pl.Series([2.0, float("nan")]), 3.0).to_list()[1] is None      # x not finite
        assert rl.chi2.sf(2.0, pl.Series([3.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.chi2.sf(2.0, pl.Series([3.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.chi2.sf(2.0, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.chi2.sf(2.0, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.chi2.sf(2.0, 3.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the whole mass moves right
        assert rl.chi2.sf(2.0, 3.0, 0.0, pl.Series([float("inf")])).to_list() == [1.0]

        # Below the support is a value, not a violation
        assert rl.chi2.sf(pl.Series([-1.0, 2.0]), 3.0).to_list()[0] == 1.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.sf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.sf(pl.Series([0.5, 2.0, 7.0]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.sf(0.5, 1.0, 0.0, 1.0), rl.chi2.sf(2.0, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.sf("x", "df", "loc", "scale"))
        assert out.columns == ["x", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.sf(pl.col("x"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.chi2.sf("x", 3.0))
            .collect())["result"].to_list() == [rl.chi2.sf(0.5, 3.0), rl.chi2.sf(2.0, 3.0)]

        # `sf` is non-increasing along a column, and keeps precision in the far tail
        out = (pl.LazyFrame({"x": [i / 10 for i in range(100)]})
            .select(result = expr.stats.chi2.sf("x", 4.0))
            .collect())["result"].to_list()
        assert all(b <= a for a, b in zip(out, out[1:]))
        assert (pl.LazyFrame({"x": [200.0, 400.0]})
            .select(result = expr.stats.chi2.sf("x", 4.0))
            .collect())["result"].to_list() == [rl.chi2.sf(200.0, 4.0), rl.chi2.sf(400.0, 4.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("nan"), None]})
            .select(result = expr.stats.chi2.sf("x", 3.0))
            .collect())["result"].to_list() == [rl.chi2.sf(0.5, 3.0), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.chi2.sf("x", 4.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CHI2.PPF(q, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2PPF:
    def test_01(self):
        qs     = np.array([0.5, 0.95, 0.05, 0.99, 0.5, 0.975, 0.5, 0.9,  0.1, 0.5,  0.5,   0.025, 0.5, 0.995, 0.5])
        dfs    = np.array([2.0, 1.0,  3.0,  10.0, 3.0, 4.0,   2.5, 7.7,  0.5, 20.0, 100.0, 2.0,   5.0, 15.0,  0.05])
        locs   = np.array([0.0, 0.0,  0.0,  0.0,  1.0, 0.0,   0.0, 0.0,  0.0, 0.0,  0.0,   5.0,   0.5, 0.0,   1000.0])
        scales = np.array([1.0, 1.0,  1.0,  1.0,  2.0, 0.5,   1.0, 1.0,  3.0, 1.0,  1.0,   2.0,   1.7, 4.0,   100.0])
        outs = np.array([rl.chi2.ppf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.chi2.ppf(qs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.ppf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.chi2.ppf(qs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999, 0.5, 1e-6, 0.5,   0.5,    1e-4, 0.999999, 0.5,    0.9,    0.01,    1 - 1e-12])
        dfs    = np.array([5.0,   5.0,       10.0, 10.0,    0.5, 1e-6, 0.05,  100.0,  2.5,  1000.0,   2000.0, 5000.0, 0.5,     3.0])
        locs   = np.array([0.0,   0.0,       0.0,  0.0,     1e6, 1e6, -1e6,   1000.0, 0.0,  0.0,      0.0,    0.0,    -1000.0, 0.0])
        scales = np.array([1.0,   1.0,       1.0,  1.0,     1e-6, 1e-6,1e6,   100.0,  1.0,  1.0,      1.0,    1.0,    100.0,   1.0])
        outs = np.array([rl.chi2.ppf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.chi2.ppf(qs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Round-trip against the CDF: F(F^{-1}(q)) = q
        for q, df in [(0.7, 4.0), (0.05, 10.0), (0.999, 2.0), (0.3, 0.5)]:
            assert rl.chi2.cdf(rl.chi2.ppf(q, df), df) == pytest.approx(q, abs=default_abs_thresh, rel=rel_thresh)
        # Complement relationship with the inverse survival function: F^{-1}(q) = S^{-1}(1 - q)
        assert rl.chi2.ppf(0.9, 4.0) == pytest.approx(rl.chi2.isf(0.1, 4.0), abs=abs_thresh, rel=rel_thresh)
        # Boundaries of the probability range
        assert rl.chi2.ppf(0.0, 3.0) == 0.0
        assert rl.chi2.ppf(0.0, 2.0, 7.0, 1.0) == 7.0
        assert rl.chi2.ppf(1.0, 3.0) == float('inf')
        # Degenerate scale = +inf
        assert rl.chi2.ppf(0.5, 3.0, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.ppf(q, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.ppf(0.5, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.ppf(0.5, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.ppf(0.5, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.chi2.ppf(pl.Series([0.1, 0.9]), 3.0).to_list() == [
            rl.chi2.ppf(0.1, 3.0), rl.chi2.ppf(0.9, 3.0)
        ]
        assert rl.chi2.ppf(0.5, pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.ppf(0.5, 1.0), rl.chi2.ppf(0.5, 5.0)
        ]
        assert rl.chi2.ppf(pl.Series([0.1, 0.9]), pl.Series([1.0, 5.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.ppf(0.1, 1.0, 0.0, 1.0), rl.chi2.ppf(0.9, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.ppf(pl.Series([0.1, 0.9]), pl.Series([3.0])).to_list() == [
            rl.chi2.ppf(0.1, 3.0), rl.chi2.ppf(0.9, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.ppf(pl.Series("q", [0.1, 0.9]), 3.0).name == "q"
        assert rl.chi2.ppf(0.5, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.ppf(pl.Series([0.1, 0.9]), 3.0).dtype == pl.Float64

        # `ppf` inverts `cdf` across a Series
        s = pl.Series([0.5, 2.0, 7.0])
        assert rl.chi2.ppf(rl.chi2.cdf(s, 4.0), 4.0).to_list() == pytest.approx(
            s.to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # The boundaries of [0; 1] are values: q = 0 is `loc`, q = 1 is +inf
        assert rl.chi2.ppf(pl.Series([0.0]), 5.0, 3.0).to_list() == [3.0]
        assert np.isinf(rl.chi2.ppf(pl.Series([1.0]), 5.0).to_list()[0])

        # Input Violations
        assert rl.chi2.ppf(pl.Series([0.5, None]), 3.0).to_list()[1] is None
        assert rl.chi2.ppf(0.5, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.chi2.ppf(0.5, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.chi2.ppf(0.5, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.ppf(pl.Series([None, None]), 3.0).to_list())
        assert rl.chi2.ppf(pl.Series([0.5, 1.1]), 3.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.chi2.ppf(pl.Series([0.5, -0.1]), 3.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.chi2.ppf(pl.Series([0.5, float("nan")]), 3.0).to_list()[1] is None      # q not a number
        assert rl.chi2.ppf(0.5, pl.Series([3.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.chi2.ppf(0.5, pl.Series([3.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.chi2.ppf(0.5, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.chi2.ppf(0.5, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.chi2.ppf(0.5, 3.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.ppf(1.1, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"q": [0.1, 0.9], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.ppf(0.1, 1.0, 0.0, 1.0), rl.chi2.ppf(0.9, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.ppf("q", "df", "loc", "scale"))
        assert out.columns == ["q", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.ppf(pl.col("q"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # +inf survives the plugin boundary as a value, it is not turned into a null
        out = (pl.LazyFrame({"q": [0.5, 1.0, 1.1, None]})
            .select(result = expr.stats.chi2.ppf("q", 5.0))
            .collect())["result"].to_list()
        assert out[0] == rl.chi2.ppf(0.5, 5.0)
        assert np.isinf(out[1])
        assert out[2] is None
        assert out[3] is None

        # `ppf` inverts `cdf` inside a single query
        out = (pl.LazyFrame({"x": [i / 4 for i in range(1, 40)]})
            .select(x = pl.col("x"), c = expr.stats.chi2.cdf("x", 4.0))
            .select(x = pl.col("x"), back = expr.stats.chi2.ppf("c", 4.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # `loc` shifts the quantile, row by row
        assert (pl.LazyFrame({"loc": [0.0, 10.0]})
            .select(result = expr.stats.chi2.ppf(0.5, 4.0, "loc"))
            .collect())["result"].to_list() == [rl.chi2.ppf(0.5, 4.0), rl.chi2.ppf(0.5, 4.0, 10.0)]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.chi2.ppf("q", 4.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CHI2.ISF(q, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2ISF:
    def test_01(self):
        qs     = np.array([0.5, 0.05, 0.95, 0.01, 0.5, 0.025, 0.5, 0.1,  0.9, 0.5,  0.5,   0.975, 0.5, 0.005, 0.5])
        dfs    = np.array([2.0, 1.0,  3.0,  10.0, 3.0, 4.0,   2.5, 7.7,  0.5, 20.0, 100.0, 2.0,   5.0, 15.0,  0.05])
        locs   = np.array([0.0, 0.0,  0.0,  0.0,  1.0, 0.0,   0.0, 0.0,  0.0, 0.0,  0.0,   5.0,   0.5, 0.0,   1000.0])
        scales = np.array([1.0, 1.0,  1.0,  1.0,  2.0, 0.5,   1.0, 1.0,  3.0, 1.0,  1.0,   2.0,   1.7, 4.0,   100.0])
        outs = np.array([rl.chi2.isf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.chi2.isf(qs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(404)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.isf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.chi2.isf(qs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999, 0.5, 1e-6, 0.5,   0.5,    1e-4, 1e-12,  0.5,    0.5,    0.99,    1e-13])
        dfs    = np.array([5.0,   5.0,       10.0, 10.0,    0.5, 1e-6, 0.05,  100.0,  2.5,  1000.0, 2000.0, 5000.0, 0.5,     3.0])
        locs   = np.array([0.0,   0.0,       0.0,  0.0,     1e6, 1e6, -1e6,   1000.0, 0.0,  0.0,    0.0,    0.0,    -1000.0, 0.0])
        scales = np.array([1.0,   1.0,       1.0,  1.0,     1e-6, 1e-6, 1e6,   100.0,  1.0,  1.0,    1.0,    1.0,    100.0,   1.0])
        outs = np.array([rl.chi2.isf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.chi2.isf(qs, dfs, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Round-trip against the SF: S(S^{-1}(q)) = q
        for q, df in [(0.3, 4.0), (0.05, 10.0), (0.001, 2.0), (0.7, 0.5)]:
            assert rl.chi2.sf(rl.chi2.isf(q, df), df) == pytest.approx(q, abs=default_abs_thresh, rel=rel_thresh)
        # Far upper tail: ISF keeps full precision where PPF(1 - q) would lose it
        assert rl.chi2.isf(1e-12, 3.0) == pytest.approx(sc.chi2.isf(1e-12, 3.0), abs=abs_thresh, rel=rel_thresh)
        # Complement relationship with the percent-point function: S^{-1}(q) = F^{-1}(1 - q)
        assert rl.chi2.isf(0.1, 4.0) == pytest.approx(rl.chi2.ppf(0.9, 4.0), abs=abs_thresh, rel=rel_thresh)
        # Boundaries of the probability range
        assert rl.chi2.isf(1.0, 3.0) == 0.0
        assert rl.chi2.isf(1.0, 2.0, 7.0, 1.0) == 7.0
        assert rl.chi2.isf(0.0, 3.0) == float('inf')
        # Degenerate scale = +inf
        assert rl.chi2.isf(0.5, 3.0, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.isf(q, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.isf(0.5, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.isf(0.5, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.isf(0.5, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.chi2.isf(pl.Series([0.1, 0.9]), 3.0).to_list() == [
            rl.chi2.isf(0.1, 3.0), rl.chi2.isf(0.9, 3.0)
        ]
        assert rl.chi2.isf(0.5, pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.isf(0.5, 1.0), rl.chi2.isf(0.5, 5.0)
        ]
        assert rl.chi2.isf(pl.Series([0.1, 0.9]), pl.Series([1.0, 5.0]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.isf(0.1, 1.0, 0.0, 1.0), rl.chi2.isf(0.9, 5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.isf(pl.Series([0.1, 0.9]), pl.Series([3.0])).to_list() == [
            rl.chi2.isf(0.1, 3.0), rl.chi2.isf(0.9, 3.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.isf(pl.Series("q", [0.1, 0.9]), 3.0).name == "q"
        assert rl.chi2.isf(0.5, pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.isf(pl.Series([0.1, 0.9]), 3.0).dtype == pl.Float64

        # `isf` inverts `sf` across a Series, and mirrors `ppf(1 - q)`
        s = pl.Series([0.5, 2.0, 7.0])
        assert rl.chi2.isf(rl.chi2.sf(s, 4.0), 4.0).to_list() == pytest.approx(
            s.to_list(), abs=default_abs_thresh, rel=default_rel_thresh)
        assert rl.chi2.isf(pl.Series([0.1, 0.9]), 4.0).to_list() == pytest.approx(
            [rl.chi2.ppf(0.9, 4.0), rl.chi2.ppf(0.1, 4.0)],
            abs=default_abs_thresh, rel=default_rel_thresh)

        # The boundaries of [0; 1] are values: q = 1 is `loc`, q = 0 is +inf
        assert rl.chi2.isf(pl.Series([1.0]), 5.0, 3.0).to_list() == [3.0]
        assert np.isinf(rl.chi2.isf(pl.Series([0.0]), 5.0).to_list()[0])

        # Input Violations
        assert rl.chi2.isf(pl.Series([0.5, None]), 3.0).to_list()[1] is None
        assert rl.chi2.isf(0.5, pl.Series([3.0, None])).to_list()[1] is None
        assert rl.chi2.isf(0.5, 3.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.chi2.isf(0.5, 3.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.isf(pl.Series([None, None]), 3.0).to_list())
        assert rl.chi2.isf(pl.Series([0.5, 1.1]), 3.0).to_list()[1] is None               # q outside [0; 1]
        assert rl.chi2.isf(pl.Series([0.5, -0.1]), 3.0).to_list()[1] is None              # q outside [0; 1]
        assert rl.chi2.isf(pl.Series([0.5, float("nan")]), 3.0).to_list()[1] is None      # q not a number
        assert rl.chi2.isf(0.5, pl.Series([3.0, 0.0])).to_list()[1] is None               # df <= 0
        assert rl.chi2.isf(0.5, pl.Series([3.0, float("inf")])).to_list()[1] is None      # df not finite
        assert rl.chi2.isf(0.5, 3.0, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.chi2.isf(0.5, 3.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.chi2.isf(0.5, 3.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.isf(1.1, 3.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([1.0, 5.0]))

    def test_09(self):
        data = {"q": [0.1, 0.9], "df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.isf(0.1, 1.0, 0.0, 1.0), rl.chi2.isf(0.9, 5.0, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.isf("q", "df", "loc", "scale"))
        assert out.columns == ["q", "df", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.isf(pl.col("q"), pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # +inf survives the plugin boundary as a value, it is not turned into a null
        out = (pl.LazyFrame({"q": [0.5, 0.0, -0.1, None]})
            .select(result = expr.stats.chi2.isf("q", 5.0))
            .collect())["result"].to_list()
        assert out[0] == rl.chi2.isf(0.5, 5.0)
        assert np.isinf(out[1])
        assert out[2] is None
        assert out[3] is None

        # `isf` inverts `sf` inside a single query, deep into the upper tail
        out = (pl.LazyFrame({"x": [i / 2 for i in range(1, 100)]})
            .select(x = pl.col("x"), s = expr.stats.chi2.sf("x", 4.0))
            .select(x = pl.col("x"), back = expr.stats.chi2.isf("s", 4.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.chi2.isf("q", 4.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- CHI2.MEDIAN(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2Median:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,   5.0, 10.0,  30.0, 100.0])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0, 0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,  1.0,   10.0, 1e-6,  1e6,   2.1])
        outs = np.array([rl.chi2.median(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.median(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(505)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.median(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.median(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        dfs    = np.array([ 5.0,   5.0,  0.5, 100.0, 2.0,     3.0, 1e3, 1e6, 1e-3, 1e-6])
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300, 10, 10, 10, 10])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0, 2, 2, 2, 2])
        outs = np.array([rl.chi2.median(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.median(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # The median is the 0.5-quantile: median = ppf(0.5)
        assert rl.chi2.median(4.0, 1.0, 2.0) == pytest.approx(rl.chi2.ppf(0.5, 4.0, 1.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Round-trip against the CDF: F(median) = 0.5
        for df in [0.5, 2.0, 4.0, 10.0]:
            assert rl.chi2.cdf(rl.chi2.median(df), df) == pytest.approx(0.5, abs=default_abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf pushes the quantile to +inf (support [loc, +inf))
        assert rl.chi2.median(3.0, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.median(df, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.median(5.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.median(5.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.chi2.median(pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.median(1.0), rl.chi2.median(5.0)
        ]
        assert rl.chi2.median(pl.Series([1.0, 5.0]), pl.Series([0.0, -1.0]),
                              pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.median(1.0, 0.0, 1.0), rl.chi2.median(5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.median(pl.Series([1.0, 5.0]), pl.Series([2.0])).to_list() == [
            rl.chi2.median(1.0, 2.0), rl.chi2.median(5.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.median(pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.median(5.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.chi2.median(pl.Series([1.0, 5.0])).dtype == pl.Float64

        # The median is `ppf(0.5)` row by row
        assert rl.chi2.median(pl.Series([1.0, 5.0]), 2.0, 3.0).to_list() == \
               rl.chi2.ppf(0.5, pl.Series([1.0, 5.0]), 2.0, 3.0).to_list()

        # Input Violations
        assert rl.chi2.median(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.chi2.median(5.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.chi2.median(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.median(pl.Series([None, None])).to_list())
        assert rl.chi2.median(pl.Series([5.0, 0.0])).to_list()[1] is None                # df <= 0
        assert rl.chi2.median(pl.Series([5.0, -1.0])).to_list()[1] is None               # df <= 0
        assert rl.chi2.median(pl.Series([5.0, float("inf")])).to_list()[1] is None       # df not finite
        assert rl.chi2.median(5.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.chi2.median(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.chi2.median(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.median(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.median(pl.Series([1.0, 5.0, 9.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.median(1.0, 0.0, 1.0), rl.chi2.median(5.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.median("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.median(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression agrees with `ppf(0.5)` inside a single query
        out = (pl.LazyFrame({"df": [1.0, 5.0, 20.0]})
            .select(m = expr.stats.chi2.median("df"), p = expr.stats.chi2.ppf(0.5, "df"))
            .collect())
        assert out["m"].to_list() == out["p"].to_list()

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(result = expr.stats.chi2.median("df"))
            .collect())["result"].to_list() == [rl.chi2.median(5.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, -1.0, None]})
            .select(result = expr.stats.chi2.median(5.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.chi2.median(5.0), None, None]
 
#-----------------------------------------------------------------------------#
# ---- CHI2.MEAN(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2Mean:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,   5.0, 10.0,  30.0, 100.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, -10.0, 1000.0, 0.0,  0.0,   3.7])
        scales = np.array([2.0,  1.0, 2.0,  0.5,  1.0,   10.0, 1e-6,  1e6,   2.1])
        outs = np.array([rl.chi2.mean(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.mean(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(606)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.mean(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.mean(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        dfs    = np.array([ 5.0,   5.0,  2.0, 100.0, 0.5,    1.0, 1e3, 1e6, 1e-3, 1e-6])
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300, 10, 10, 10, 10])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0, 2, 2, 2, 2])
        outs = np.array([rl.chi2.mean(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.mean(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Closed form: E[X] = loc + df * scale
        assert rl.chi2.mean(7.0, 3.0, 2.0) == pytest.approx(3.0 + 7.0 * 2.0, abs=abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf yields an infinite mean
        assert rl.chi2.mean(3.0, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.mean(df, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.mean(5.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.mean(5.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.chi2.mean(pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.mean(1.0), rl.chi2.mean(5.0)
        ]
        assert rl.chi2.mean(pl.Series([1.0, 5.0]), pl.Series([0.0, -1.0]),
                            pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.mean(1.0, 0.0, 1.0), rl.chi2.mean(5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.mean(pl.Series([1.0, 5.0]), pl.Series([2.0])).to_list() == [
            rl.chi2.mean(1.0, 2.0), rl.chi2.mean(5.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.mean(pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.mean(5.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.chi2.mean(pl.Series([1.0, 5.0])).dtype == pl.Float64

        # Closed form row by row: E[X] = loc + df * scale
        assert rl.chi2.mean(pl.Series([1.0, 5.0]), 2.0, 3.0).to_list() == pytest.approx(
            [2.0 + 1.0 * 3.0, 2.0 + 5.0 * 3.0], abs=abs_thresh, rel=rel_thresh)

        # An integer column is cast to Float64, it is not rejected
        assert rl.chi2.mean(pl.Series([1, 5])).to_list() == [
            rl.chi2.mean(1.0), rl.chi2.mean(5.0)
        ]

        # Input Violations
        assert rl.chi2.mean(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.chi2.mean(5.0, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.chi2.mean(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.mean(pl.Series([None, None])).to_list())
        assert rl.chi2.mean(pl.Series([5.0, 0.0])).to_list()[1] is None                # df <= 0
        assert rl.chi2.mean(pl.Series([5.0, -1.0])).to_list()[1] is None               # df <= 0
        assert rl.chi2.mean(pl.Series([5.0, float("inf")])).to_list()[1] is None       # df not finite
        assert rl.chi2.mean(5.0, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.chi2.mean(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.chi2.mean(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.chi2.mean(5.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.mean(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.mean(pl.Series([1.0, 5.0, 9.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.mean(1.0, 0.0, 1.0), rl.chi2.mean(5.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.mean("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.mean(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression reproduces the closed form inside a query
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.mean("df", "loc", "scale")
                           - (pl.col("loc") + pl.col("df") * pl.col("scale")))
            .collect())["result"].to_list() == pytest.approx([0.0, 0.0], abs=abs_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, -1.0, None]})
            .select(result = expr.stats.chi2.mean("df"))
            .collect())["result"].to_list() == [rl.chi2.mean(5.0), None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.chi2.mean(5.0, "loc"))
            .collect())["result"].to_list() == [rl.chi2.mean(5.0), None, None]
 
#-----------------------------------------------------------------------------#
# ---- CHI2.VAR(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2Var:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,  3.0,  5.0, 10.0, 30.0, 100.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, 1.0,  0.0, -4.0,  2.0,  0.0,  10.0])
        scales = np.array([2.0,  1.0, 3.0,  0.5, 2.0,  1.0,  1.5,  4.0,  0.1, 100.0])
        outs = np.array([rl.chi2.var(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.var(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(707)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.var(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.var(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        dfs    = np.array([ 3.0,    3.0,   5.0, 50.0,   2.5,    2.5, 1e3, 1e6, 1e-3, 1e-6])
        locs   = np.array([ 0.0,    0.0,   0.0,  0.0,  1e10,  -1e10, 10, 10, 10, 10])
        scales = np.array([1e-150, 1e150,  1.0,  1.0,   1.0,    1.0, 2, 2, 2, 2])
        outs = np.array([rl.chi2.var(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.var(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Closed form: Var[X] = 2 * df * scale**2
        assert rl.chi2.var(7.0, 3.0, 2.0) == pytest.approx(2.0 * 7.0 * 2.0 ** 2, abs=abs_thresh, rel=rel_thresh)
        # The variance is independent of the location parameter
        assert rl.chi2.var(5.0, 100.0, 2.0) == rl.chi2.var(5.0, -50.0, 2.0)
        # Degenerate scale = +inf yields an infinite variance
        assert rl.chi2.var(3.0, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.var(df, 0.0, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.var(5.0, 0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.chi2.var(pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.var(1.0), rl.chi2.var(5.0)
        ]
        assert rl.chi2.var(pl.Series([1.0, 5.0]), pl.Series([0.0, -1.0]),
                           pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.var(1.0, 0.0, 1.0), rl.chi2.var(5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.var(pl.Series([1.0, 5.0]), 0.0, pl.Series([2.0])).to_list() == [
            rl.chi2.var(1.0, 0.0, 2.0), rl.chi2.var(5.0, 0.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.var(pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.var(5.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.chi2.var(pl.Series([1.0, 5.0])).dtype == pl.Float64

        # Closed form row by row: Var[X] = 2 * df * scale**2
        assert rl.chi2.var(pl.Series([1.0, 5.0]), 0.0, 3.0).to_list() == pytest.approx(
            [2.0 * 1.0 * 9.0, 2.0 * 5.0 * 9.0], abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the variance and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert rl.chi2.var(5.0, pl.Series([0.0, float("inf")])).to_list() == [
            rl.chi2.var(5.0), rl.chi2.var(5.0)
        ]

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.chi2.var(5.0, pl.Series([0.0, None])).to_list()[1] is None

        # Input Violations
        assert rl.chi2.var(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.chi2.var(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.var(pl.Series([None, None])).to_list())
        assert rl.chi2.var(pl.Series([5.0, 0.0])).to_list()[1] is None              # df <= 0
        assert rl.chi2.var(pl.Series([5.0, -1.0])).to_list()[1] is None             # df <= 0
        assert rl.chi2.var(pl.Series([5.0, float("inf")])).to_list()[1] is None     # df not finite
        assert rl.chi2.var(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None    # scale <= 0
        assert rl.chi2.var(5.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None   # scale <= 0
        assert rl.chi2.var(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.chi2.var(5.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.var(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.var(pl.Series([1.0, 5.0, 9.0]), 0.0, pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.var(1.0, 0.0, 1.0), rl.chi2.var(5.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.var("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.var(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0]})
            .select(result = expr.stats.chi2.var(5.0, "loc"))
            .collect())["result"].to_list() == [rl.chi2.var(5.0), rl.chi2.var(5.0)]

        # `std` is the square root of `var` inside a single query
        out = (pl.LazyFrame({"df": [1.0, 5.0, 20.0]})
            .select(v = expr.stats.chi2.var("df", 0.0, 3.0), s = expr.stats.chi2.std("df", 0.0, 3.0))
            .collect())
        assert out["v"].to_list() == pytest.approx(
            [s ** 2 for s in out["s"].to_list()], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(result = expr.stats.chi2.var("df"))
            .collect())["result"].to_list() == [rl.chi2.var(5.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.chi2.var(5.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.chi2.var(5.0), None, None]
 
#-----------------------------------------------------------------------------#
# ---- CHI2.STD(df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2Std:
    def test_01(self):
        dfs    = np.array([0.5,  1.0, 1.5,  2.0, 2.5,  3.0,  5.0, 10.0, 30.0, 100.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, 1.0,  0.0, -4.0,  2.0,  0.0,  10.0])
        scales = np.array([2.0,  1.0, 3.0,  0.5, 2.0,  1.0,  1.5,  4.0,  0.1, 100.0])
        outs = np.array([rl.chi2.std(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.std(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(808)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.std(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.std(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        dfs    = np.array([ 3.0,    3.0,   5.0, 50.0,   2.5,    2.5, 1e3, 1e6, 1e-3, 1e-6])
        locs   = np.array([ 0.0,    0.0,   0.0,  0.0,  1e10,  -1e10, 10, 10, 10, 10])
        scales = np.array([1e-300, 1e150,  1.0,  1.0,   1.0,    1.0, 2, 2, 2, 2])
        outs = np.array([rl.chi2.std(df, loc, scale) for (df, loc, scale) in zip(dfs, locs, scales)])
        refs = sc.chi2.std(dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Closed form: Std[X] = scale * sqrt(2 * df)
        assert rl.chi2.std(7.0, 3.0, 2.0) == pytest.approx(2.0 * np.sqrt(2.0 * 7.0), abs=abs_thresh, rel=rel_thresh)
        # The standard deviation is the square root of the variance
        assert rl.chi2.std(7.0, 0.0, 3.0) == pytest.approx(np.sqrt(rl.chi2.var(7.0, 0.0, 3.0)), abs=abs_thresh, rel=rel_thresh)
        # The standard deviation is independent of the location parameter
        assert rl.chi2.std(5.0, 100.0, 2.0) == rl.chi2.std(5.0, -50.0, 2.0)
        # Degenerate scale = +inf yields an infinite standard deviation
        assert rl.chi2.std(3.0, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.std(df, 0.0, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.std(5.0, 0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.chi2.std(pl.Series([1.0, 5.0])).to_list() == [
            rl.chi2.std(1.0), rl.chi2.std(5.0)
        ]
        assert rl.chi2.std(pl.Series([1.0, 5.0]), pl.Series([0.0, -1.0]),
                           pl.Series([1.0, 2.0])).to_list() == [
            rl.chi2.std(1.0, 0.0, 1.0), rl.chi2.std(5.0, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.chi2.std(pl.Series([1.0, 5.0]), 0.0, pl.Series([2.0])).to_list() == [
            rl.chi2.std(1.0, 0.0, 2.0), rl.chi2.std(5.0, 0.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.chi2.std(pl.Series("df", [1.0, 5.0])).name == "df"
        assert rl.chi2.std(5.0, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.chi2.std(pl.Series([1.0, 5.0])).dtype == pl.Float64

        # Closed form row by row: Std[X] = scale * sqrt(2 * df)
        assert rl.chi2.std(pl.Series([1.0, 5.0]), 0.0, 3.0).to_list() == pytest.approx(
            [3.0 * np.sqrt(2.0), 3.0 * np.sqrt(10.0)], abs=abs_thresh, rel=rel_thresh)

        # ... and it is the square root of `var` across the Series
        assert rl.chi2.std(pl.Series([1.0, 5.0]), 0.0, 3.0).to_list() == pytest.approx(
            [np.sqrt(v) for v in rl.chi2.var(pl.Series([1.0, 5.0]), 0.0, 3.0).to_list()],
            abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the standard deviation and is not validated either
        assert rl.chi2.std(5.0, pl.Series([0.0, float("inf")])).to_list() == [
            rl.chi2.std(5.0), rl.chi2.std(5.0)
        ]

        # ... but a *null* `loc` still nulls the row
        assert rl.chi2.std(5.0, pl.Series([0.0, None])).to_list()[1] is None

        # Input Violations
        assert rl.chi2.std(pl.Series([5.0, None])).to_list()[1] is None
        assert rl.chi2.std(5.0, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.chi2.std(pl.Series([None, None])).to_list())
        assert rl.chi2.std(pl.Series([5.0, 0.0])).to_list()[1] is None              # df <= 0
        assert rl.chi2.std(pl.Series([5.0, -1.0])).to_list()[1] is None             # df <= 0
        assert rl.chi2.std(pl.Series([5.0, float("inf")])).to_list()[1] is None     # df not finite
        assert rl.chi2.std(5.0, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None    # scale <= 0
        assert rl.chi2.std(5.0, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None   # scale <= 0
        assert rl.chi2.std(5.0, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.chi2.std(5.0, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.chi2.std(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.std(pl.Series([1.0, 5.0, 9.0]), 0.0, pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"df": [1.0, 5.0], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.chi2.std(1.0, 0.0, 1.0), rl.chi2.std(5.0, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.chi2.std("df", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.chi2.std(pl.col("df"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0]})
            .select(result = expr.stats.chi2.std(5.0, "loc"))
            .collect())["result"].to_list() == [rl.chi2.std(5.0), rl.chi2.std(5.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(result = expr.stats.chi2.std("df"))
            .collect())["result"].to_list() == [rl.chi2.std(5.0), None, None]
        assert (pl.LazyFrame({"scale": [1.0, -1.0, None]})
            .select(result = expr.stats.chi2.std(5.0, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.chi2.std(5.0), None, None]
 
#-----------------------------------------------------------------------------#
# ---- CHI2.INTERVAL(confidence, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestChi2Interval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.99, 0.50, 0.80, 0.95, 0.95, 0.75, 0.95, 0.99, 0.0])
        dfs    = np.array([10.0,  5.0,  3.0, 20.0,  2.5,  1.0,  0.5, 30.0, 15.0,  4.0, 5.0])
        locs   = np.array([ 0.0,  5.0, -3.0,  0.0,  1.0,  0.0,  0.0, -5.0, 10.0, 50.0, 2.0])
        scales = np.array([ 1.0,  2.0,  1.0,  1.0,  0.5,  1.0,  1.0,  2.0,  3.0, 10.0, 3.0])
        outs = np.array([rl.chi2.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        refs = np.array([sc.chi2.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # confidence = 1 spans the whole support: [loc, +inf)
        assert rl.chi2.interval(1.0, 5.0, 0.0, 1.0) == sc.chi2.interval(1.0, 5.0, 0.0, 1.0)
 
    def test_02(self):
        rng    = np.random.RandomState(909)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        dfs    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.chi2.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        refs = np.array([sc.chi2.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95, 0.5, 0.5, 0.5, 0.5])
        dfs    = np.array([  5.0,        5.0,     10.0,     10.0,  5.0,   5.0,  5.0, 1e3, 1e6, 1e-3, 1e-6])
        locs   = np.array([  0.0,        0.0,      0.0,      0.0,  1e6,  -1e6,  0.0, 10, 10, 10, 10])
        scales = np.array([  1.0,        1.0,      1.0,      1.0, 1e-6,   1e6,  1e6, 2, 2, 2, 2])
        outs = np.array([rl.chi2.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        qs   = (1.0 - confs) / 2.0
        refs = np.array([(sc.chi2.ppf(q, df, loc, scale), sc.chi2.isf(q, df, loc, scale))
                        for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Bounds are the symmetric-probability quantiles: [ppf((1-c)/2), isf((1-c)/2)]
        assert rl.chi2.interval(0.90, 7.0, 1.0, 2.0) == pytest.approx(
            (rl.chi2.ppf(0.05, 7.0, 1.0, 2.0), rl.chi2.isf(0.05, 7.0, 1.0, 2.0)),
            abs=abs_thresh, rel=rel_thresh,
        )
        # confidence = 0 collapses both bounds onto the median
        assert rl.chi2.interval(0.0, 5.0, 3.0, 2.0) == pytest.approx(sc.chi2.interval(0.0, 5.0, 3.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # confidence = 1 spans the whole support: [loc, +inf)
        assert rl.chi2.interval(1.0, 2.0, 7.0, 1.0) == sc.chi2.interval(1.0, 2.0, 7.0, 1.0)
        # Degenerate scale = +inf pushes both quantiles to +inf
        assert rl.chi2.interval(0.95, 4.0, 0.0, float('inf')) == (float('inf'), float('inf'))
 
    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.interval(conf, 5.0, 0.0, 1.0)
 
    def test_05(self):
        for df in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.interval(0.95, df, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.interval(0.95, 5.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.chi2.interval(0.95, 5.0, 0.0, scale)

    def test_08(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.chi2.interval(0.95, 4.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.chi2.interval(0.95, pl.Series([5.0, 20.0]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.chi2.interval(0.95, 5.0)
        assert (lower[1], upper[1]) == rl.chi2.interval(0.95, 20.0)

        # Both halves carry the broadcast name
        lower, upper = rl.chi2.interval(0.95, pl.Series("df", [5.0, 20.0]))
        assert lower.name == "df" and upper.name == "df"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.chi2.interval(pl.Series([0.90, 0.95]), pl.Series([5.0]))
        assert (lower[1], upper[1]) == rl.chi2.interval(0.95, 5.0)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.chi2.interval(0.95, 5.0, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.chi2.interval(0.95, 5.0, 100.0)
        lower, upper = rl.chi2.interval(0.95, 5.0, 0.0, pl.Series([1.0, 2.0]))
        assert (lower[1], upper[1]) == rl.chi2.interval(0.95, 5.0, 0.0, 2.0)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.chi2.interval(confs, 7.0, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.chi2.ppf(qs, 7.0, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.chi2.isf(qs, 7.0, 1.0, 2.0).to_list()

        # confidence == 1.0 is the degenerate case: [loc, +inf), which is why both
        # halves are Float64
        lower, upper = rl.chi2.interval(pl.Series([0.95, 1.0]), 5.0, 3.0)
        assert lower.to_list()[1] == 3.0
        assert np.isinf(upper.to_list()[1])

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.chi2.interval(pl.Series([0.95, None]), 5.0),
            rl.chi2.interval(pl.Series([0.95, 1.5]), 5.0),                # confidence outside [0; 1]
            rl.chi2.interval(pl.Series([0.95, -0.5]), 5.0),               # confidence outside [0; 1]
            rl.chi2.interval(pl.Series([0.95, float("nan")]), 5.0),       # confidence not a number
            rl.chi2.interval(0.95, pl.Series([5.0, None])),
            rl.chi2.interval(0.95, pl.Series([5.0, 0.0])),                # df <= 0
            rl.chi2.interval(0.95, pl.Series([5.0, float("inf")])),       # df not finite
            rl.chi2.interval(0.95, 5.0, pl.Series([0.0, float("inf")])),  # loc not finite
            rl.chi2.interval(0.95, 5.0, 0.0, pl.Series([1.0, 0.0])),      # scale <= 0
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.chi2.interval(1.5, 5.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.chi2.interval(0.95, pl.Series([5.0, 20.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_09(self):
        data = {"df": [5.0, 20.0]}
        lo_want = [rl.chi2.interval(0.95, 5.0)[0], rl.chi2.interval(0.95, 20.0)[0]]
        hi_want = [rl.chi2.interval(0.95, 5.0)[1], rl.chi2.interval(0.95, 20.0)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.chi2.interval(0.95, "df"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.chi2.interval(0.95, "df"))
            .unnest("ci"))
        assert out.columns == ["df", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.chi2.interval(0.95, "df").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles - `ppf((1-c)/2)` on the
        # low side and `isf((1-c)/2)` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.chi2.interval("c", 7.3, 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.chi2.interval(c, 7.3, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == [rl.chi2.interval(c, 7.3, 1.0, 2.0)[1] for c in confs]

        # confidence == 1.0 gives (loc, +inf), the case a bounded output dtype would
        # break on; confidence == 0.0 collapses both halves onto the median
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.chi2.interval("c", 5.0, 4.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == 4.0
        assert np.isinf(out["ci"].struct.field("upper").to_list()[0])
        assert out["ci"].struct.field("lower").to_list()[1] == rl.chi2.median(5.0, 4.0)
        assert out["ci"].struct.field("upper").to_list()[1] == pytest.approx(
            rl.chi2.median(5.0, 4.0), abs=abs_thresh, rel=rel_thresh
        )

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.chi2.interval("c", 5.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.chi2.interval(0.95, 5.0)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.chi2.interval(0.95, 5.0)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"df": [5.0, 0.0, None]})
            .select(ci = expr.stats.chi2.interval(0.95, "df"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.chi2.interval(0.95, 5.0)[0], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.chi2.interval("c", 4.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()
