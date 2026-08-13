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
class TestGammaExamples:
    def test_rvs(self):
        assert rl.gamma.rvs(2.0, 0.0, 1.0, 5, 123).to_list() == [5.413095188277962, 2.63790245775032, 0.6304136917981381, 1.8977294387504955, 3.156351488722945]
        assert rl.gamma.rvs(1.0, random_state = 123).to_list() == [0.9431259821128833]
        assert rl.gamma.rvs(3.0, 0.0, 2.0, random_state = 123).to_list() == [14.02255661278178]

    def test_pdf(self):
        assert rl.gamma.pdf(1.0, 2.0) == 0.36787944117144233
        assert rl.gamma.pdf(3.0, 4.0) == 0.22404180765538775
        assert rl.gamma.pdf(5.0, 3.0, 1.0, 2.0) == 0.1353352832366127
 
    def test_cdf(self):
        assert rl.gamma.cdf(1.0, 2.0) == 0.26424111765711533
        assert rl.gamma.cdf(3.0, 4.0) == 0.3527681112177688
        assert rl.gamma.cdf(5.0, 3.0, 1.0, 2.0) == 0.3233235838169365
 
    def test_sf(self):
        assert rl.gamma.sf(1.0, 2.0) == 0.7357588823428846
        assert rl.gamma.sf(3.0, 4.0) == 0.6472318887822313
        assert rl.gamma.sf(5.0, 3.0, 1.0, 2.0) == 0.6766764161830635
 
    def test_ppf(self):
        assert rl.gamma.ppf(0.5, 2.0) == 1.6783469900166605
        assert rl.gamma.ppf(0.95, 4.0) == 7.753656527932725
        assert rl.gamma.ppf(0.5, 3.0, 1.0, 2.0) == 6.348120627447122
 
    def test_isf(self):
        assert rl.gamma.isf(0.05, 4.0) == 7.753656527932726
        assert rl.gamma.isf(1e-12, 3.0) == 34.052374190075696
        assert rl.gamma.isf(0.5, 3.0, 1.0, 2.0) == 6.348120627447122
 
    def test_median(self):
        assert rl.gamma.median(2.0) == 1.6783469900166605
        assert rl.gamma.median(4.0) == 3.6720607488508965
        assert rl.gamma.median(3.0, 1.0, 2.0) == 6.348120627447122
 
    def test_mean(self):
        assert rl.gamma.mean(2.0) == 2.0
        assert rl.gamma.mean(4.0) == 4.0
        assert rl.gamma.mean(3.0, 1.0, 2.0) == 7.0
 
    def test_var(self):
        assert rl.gamma.var(2.0) == 2.0
        assert rl.gamma.var(4.0) == 4.0
        assert rl.gamma.var(3.0, 1.0, 2.0) == 12.0
 
    def test_std(self):
        assert rl.gamma.std(2.0) == 1.4142135623730951
        assert rl.gamma.std(4.0) == 2.0
        assert rl.gamma.std(3.0, 1.0, 2.0) == 3.4641016151377544
 
    def test_interval(self):
        assert rl.gamma.interval(0.95, 4.0) == (1.089865373626325, 8.767273069742323)
        assert rl.gamma.interval(0.99, 10.0, 2.0, 1.0) == (5.716922131467118, 21.998423156469322)
        assert rl.gamma.interval(0.90, 3.0, 0.0, 2.0) == (1.6353828943279065, 12.591587243743982)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestGammaPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [0.5, 2.0, 7.0], "a": [0.5, 1.5, 3.0]})
        out = lf.with_columns(
            pdf      = expr.stats.gamma.pdf("x", "a"),
            cdf      = expr.stats.gamma.cdf("x", "a"),
            sf       = expr.stats.gamma.sf("x", "a"),
            ppf      = expr.stats.gamma.ppf(pl.lit(0.5), "a"),
            isf      = expr.stats.gamma.isf(pl.lit(0.5), "a"),
            median   = expr.stats.gamma.median("a"),
            mean     = expr.stats.gamma.mean("a"),
            var      = expr.stats.gamma.var("a"),
            std      = expr.stats.gamma.std("a"),
            rvs      = expr.stats.gamma.rvs("a", random_state=1),
            interval = expr.stats.gamma.interval(pl.lit(0.95), "a"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- GAMMA.RVS(a, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestGammaRVS:
    def test_01(self):
        params = [
            (1.0,    0.0,    1.0,  3,      123),
            (5.0,    0.0,    1.0,  100,    42),
            (2.0,    5.0,    2.0,  5000,   123),
            (10.0,  -2.0,    1.0,  5000,   123),
            (1000.0, 0.0,    1.0,  5000,   123),
            (20.0,   0.0,    4.0,  2000,   123),
            (3.0,    10.0,   0.0,  10,     123),
            (0.5,    2.0,    0.0,  10,     123),
        ]
        for a, loc, scale, size, seed in params:
            out = rl.gamma.rvs(a, loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        a_s    = rng.uniform(0.5, 50.0, 10)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for a, loc, scale, seed in zip(a_s, locs, scales, seeds):
            out1 = rl.gamma.rvs(a, loc, scale, 50, int(seed)).to_numpy()
            out2 = rl.gamma.rvs(a, loc, scale, 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for a, loc, scale, seed in zip(a_s, locs, scales, seeds):
            samples = np.array(rl.gamma.rvs(a, loc, scale, n, int(seed)))
            var     = a * scale ** 2
            mu4     = (3 + 6 / a) * var ** 2
            se_mean = np.sqrt(var / n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + a * scale)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
    def test_03(self):
        params = [
            (0.5,  1e10,   1.0,    1000,   123),
            (0.5, -1e10,   1.0,    1000,   123),
            (5.0,  0.0,    1e-6,   1000,   123),
            (5.0,  0.0,    1e6,    1000,   123),
            (10.0, 1e6,    1e3,    1000,   123),
            (3.0,  1e10,   0.0,    100,    123),
            (2.0,  0.0,    1.0,    200000, 123),
        ]
        for a, loc, scale, size, seed in params:
            out = rl.gamma.rvs(a, loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for a in [0.0, -1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.rvs(a, 0, 1, 5)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.rvs(2, loc, 1, 5)
 
    def test_06(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.rvs(2, 0, scale, 5)
 
    def test_07(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.gamma.rvs(2, 0, 1, size)
 
    def test_08(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.gamma.rvs(2, 0, 1, 5, random_state)

    def test_09(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.gamma.rvs(pl.Series([1.0, 2.0]))
        with pytest.raises(Exception):
            rl.gamma.rvs(2.0, pl.Series([0.0, 5.0]))
        with pytest.raises(Exception):
            rl.gamma.rvs(2.0, 0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"a": [2.0] * 7})
            .select(d = expr.stats.gamma.rvs("a", random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        assert all(v > 0.0 for v in out["d"].to_list())

        # Same seed, same values
        again = (pl.LazyFrame({"a": [2.0] * 7})
            .select(d = expr.stats.gamma.rvs("a", random_state=123))
            .collect())
        assert again["d"].to_list() == out["d"].to_list()

        # Documented divergence: the expression is keyed by row index and the eager
        # form walks a sequential stream, so the same seed gives different values
        assert (pl.LazyFrame({"a": [2.0] * 200})
            .select(d = expr.stats.gamma.rvs("a", random_state=123))
            .collect())["d"].to_list() != rl.gamma.rvs(2.0, 0.0, 1.0, 200, 123).to_list()

    def test_10(self):
        # Engine invariance - the reason the draw is keyed by row index
        lf = pl.LazyFrame({"a": [2.0] * 100_000})
        e = expr.stats.gamma.rvs("a", random_state=123)
        a = lf.select(d = e).collect(engine="in-memory")["d"].to_list()
        b = lf.select(d = e).collect(engine="streaming")["d"].to_list()
        assert a == b

        # A per-call stream would emit 16 identical 62 500-row morsels
        assert a[:62_500] != a[62_500:]

        # Slicing is stable
        assert lf.select(d = e).head(3).collect()["d"].to_list() == a[:3]

        # A row's draw travels with the row: reversing the frame permutes the
        # results, it does not redraw them
        frame = pl.DataFrame({"a": [2.0] * 50}).with_row_index("i")
        f = frame.with_columns(d = expr.stats.gamma.rvs("a", random_state=7, index="i"))
        g = frame.reverse().with_columns(d = expr.stats.gamma.rvs("a", random_state=7, index="i"))
        assert g.sort("i")["d"].to_list() == f["d"].to_list()

        # `a == 1` takes the exponential shortcut and `a < 1` the boosted branch of
        # `rvs_gamma_at`, which consumes a variable number of words per draw - the row
        # keying has to survive both
        for shape in [1.0, 0.5]:
            lf = pl.LazyFrame({"a": [shape] * 100_000})
            e = expr.stats.gamma.rvs("a", random_state=321)
            assert lf.select(d = e).collect(engine="in-memory")["d"].to_list() == \
                   lf.select(d = e).collect(engine="streaming")["d"].to_list()

    def test_11(self):
        # Per-row parameters, including `loc` and `scale`
        out = (pl.LazyFrame({"a": [2.0, 2.0], "loc": [0.0, 100.0], "scale": [1.0, 2.0]})
            .select(d = expr.stats.gamma.rvs("a", "loc", "scale", random_state=99))
            .collect())["d"].to_list()
        assert out[0] > 0.0
        assert out[1] > 100.0

        # `scale == 0` is degenerate and `rvs_gamma_at` short-circuits it without touching
        # the generator, so every row is `loc` for any seed - and for no seed at all
        assert (pl.LazyFrame({"a": [2.0] * 32})
            .select(d = expr.stats.gamma.rvs("a", 7.0, 0.0, random_state=5))
            .collect())["d"].to_list() == [7.0] * 32
        assert (pl.LazyFrame({"a": [2.0] * 32})
            .select(d = expr.stats.gamma.rvs("a", 7.0, 0.0))
            .collect())["d"].to_list() == [7.0] * 32

        # Nulls and domain violations null the row, they do not abort the query
        out = (pl.LazyFrame({"a": [2.0, None, 0.0, -1.0, float("inf"), float("nan")]})
            .select(d = expr.stats.gamma.rvs("a", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # null in
        assert out[2] is None                      # a <= 0
        assert out[3] is None                      # a <= 0
        assert out[4] is None                      # a not finite
        assert out[5] is None                      # a not finite

        out = (pl.LazyFrame({"scale": [1.0, -1.0, float("inf"), None]})
            .select(d = expr.stats.gamma.rvs(2.0, 0.0, "scale", random_state=1))
            .collect())["d"].to_list()
        assert out[0] is not None
        assert out[1] is None                      # scale < 0
        assert out[2] is None                      # scale not finite
        assert out[3] is None                      # null in

        assert (pl.LazyFrame({"loc": [0.0, float("inf")]})
            .select(d = expr.stats.gamma.rvs(2.0, "loc", random_state=1))
            .collect())["d"].to_list()[1] is None  # loc not finite

        # All-literal parameters still produce one draw per row, because the default
        # index supplies the length
        assert (pl.LazyFrame({"anything": [0] * 4})
            .select(d = expr.stats.gamma.rvs(2.0, random_state=1))
            .collect()).height == 4

        # Distributional sanity, mirroring test_02
        n_draws = 100_000
        vals = (pl.LazyFrame({"a": [2.0] * n_draws})
            .select(d = expr.stats.gamma.rvs("a", 0.0, 2.0, random_state=2024))
            .collect())["d"]
        var     = 2.0 * 2.0 ** 2
        mu4     = (3 + 6 / 2.0) * var ** 2
        se_mean = (var / n_draws) ** 0.5
        se_var  = (max(mu4 - var ** 2, 0.0) / n_draws) ** 0.5
        assert abs(vals.mean() - 2.0 * 2.0) < 6 * se_mean
        assert abs(vals.var() - var) < 6 * se_var

    def test_12(self):
        # Documented caveat: `pl.int_range(pl.len())` restarts at 0 inside each group,
        # so a fixed seed repeats the same draws in every group
        frame = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "a": [2.0] * 100})
        d = frame.with_columns(
            d = expr.stats.gamma.rvs("a", random_state=5).over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        d = (frame.group_by("g", maintain_order=True)
            .agg(expr.stats.gamma.rvs("a", random_state=5)))["a"].to_list()
        assert d[0] == d[1]

        # ... and it is not a property of the seed: an unseeded expression draws one
        # base seed per call, and the call is flat, so the groups still coincide
        d = frame.with_columns(
            d = expr.stats.gamma.rvs("a").over("g"))["d"].to_list()
        assert d[:50] == d[50:]

        # ... and a global row index is the documented fix
        d = (frame.with_row_index("i")
            .with_columns(d = expr.stats.gamma.rvs("a", random_state=5, index="i").over("g"))
            )["d"].to_list()
        assert d[:50] != d[50:]

        # Documented caveat: independent columns need distinct seeds
        out = pl.DataFrame({"a": [2.0] * 100}).with_columns(
            x = expr.stats.gamma.rvs("a", random_state=1),
            y = expr.stats.gamma.rvs("a", random_state=2),
        )
        assert out["x"].to_list() != out["y"].to_list()

    def test_13(self):
        # The expression must accept the same seeds the eager form does, which means
        # the whole u64 range has to survive the pickled kwargs boundary
        for random_state in [0, 2**53, 2**63 - 1, 2**63, 2**64 - 1]:
            out = (pl.LazyFrame({"a": [2.0] * 4})
                .select(d = expr.stats.gamma.rvs("a", random_state=random_state))
                .collect())
            assert out.height == 4
            assert all(v > 0.0 for v in out["d"].to_list())

        # Seeds either side of the signed boundary stay distinct
        def draw(random_state):
            return (pl.LazyFrame({"a": [2.0] * 50})
                .select(d = expr.stats.gamma.rvs("a", random_state=random_state))
                .collect())["d"].to_list()
        assert draw(2**63 - 1) != draw(2**63)

        # Rejected the same way the eager form rejects them, and on the Python side
        for random_state in ["abc", -1, 1.5, 2**64]:
            with pytest.raises(Exception):
                expr.stats.gamma.rvs("a", random_state=random_state)

#-----------------------------------------------------------------------------#
# ---- GAMMA.PDF(x, a, loc, scale)
#-----------------------------------------------------------------------------#
def _gamma_pdf_ref_scalar(x, a, loc=0.0, scale=1.0):
    """Reference gamma pdf at a single point, returned as a Python float.
    """
    x = float(x)
    a = float(a)
    loc = float(loc)
    scale = float(scale)
 
    # Degenerate scale = +inf : the density is 0 everywhere.
    if math.isinf(scale) and scale > 0.0:
        return 0.0
 
    z = (x - loc) / scale
 
    # Below the support: f(x) = 0 for x < loc  (i.e. z < 0).
    if z < 0.0:
        return 0.0
 
    # Lower boundary z = 0 (closed form; z^(a-1) is singular there):
    #   +inf for a < 1,  1/scale for a == 1,  0 for a > 1.
    if z == 0.0:
        if a < 1.0:
            return math.inf
        elif a == 1.0:
            return 1.0 / scale
        else:
            return 0.0
 
    # Interior z > 0: evaluate the density exactly, then round once.
    with mp.workdps(50):
        aa = mp.mpf(a)
        zz = mp.mpf(z)
        # Standard gamma(a) density at z:  z^(a-1) e^(-z) / Gamma(a),
        # then the /scale Jacobian from the loc-scale transform.
        val = (zz ** (aa - 1)) * mp.e ** (-zz) / mp.gamma(aa) / mp.mpf(scale)
        try:
            return float(val)               # underflow -> 0.0 automatically
        except OverflowError:
            return math.inf                 # overflow (e.g. a<1, z->0+) -> inf
 
 
def gamma_pdf_ref(x, a, loc=0.0, scale=1.0):
    """Vectorized reference. Accepts scalars or array-likes.
     Returns a float for scalar input, else an ndarray of float64.
    """
    xb, ab, locb, scaleb = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(loc, dtype=float),
        np.asarray(scale, dtype=float),
    )
    out = np.empty(xb.shape, dtype=np.float64)
    flat = out.ravel()
    for i, (xi, ai, li, si) in enumerate(
        zip(xb.ravel(), ab.ravel(), locb.ravel(), scaleb.ravel())
    ):
        flat[i] = _gamma_pdf_ref_scalar(xi, ai, li, si)
    if out.ndim == 0:
        return float(out)
    return out

class TestGammaPDF:
    def test_01(self):
        xs     = np.array([1.0, 3.0, 5.0, 2.0, 0.5, 6.0, 4.0, 0.7, 10.0, -3.0, 0.0, 0.0, 3.3, 50.0, 0.2, 1.44e-97])
        a_s    = np.array([1.0, 2.0, 1.5, 1.25, 0.75, 5.0, 0.25, 3.85, 50.0, 2.0, 1.0, 2.0, 2.5, 10.0, 1.5, 1.0])
        locs   = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0,  0.0, 0.0,  0.0, -5.0, 0.0, 0.0, 0.5,  0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 2.0, 1.0, 1.0, 1.0,  3.0, 1.0,  1.0,  2.0, 5.0, 1.0, 1.7,  4.0, 1.0, 1e-100])
        outs = np.array([rl.gamma.pdf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = gamma_pdf_ref(xs, a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.pdf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = gamma_pdf_ref(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e6,  1e6,  0.0,  1e-300, 200.0, 0.0,  0.0, 1e-3, 1e-4,  0.5, 500.0, 1000.0, 2000.0, 10000.0,          1.0, 0.0,  0.0,  5.0, 0.0, 3.0, 0.0, 2.0, -1.0, 1.0, 1750.0])
        a_s    = np.array([2.5, 25.0, 1.5,     2.5,   2.0, 1.0, 10.0, 5e-4, 5e-5, 5e-4,  500.0, 1000.0, 2000.0, 10000.0,          1.5, 0.5, 0.25, 0.75, 1.0, 1.0, 1.5, 2.5,  2.0, 1.5, 2000.0])
        locs   = np.array([0.0,  0.0, 0.0,     0.0,   0.0, 0.0,  0.0,  0.0,  0.0,  0.0,    0.0,    0.0,    0.0,     0.0,          0.0, 0.0,  0.0,  5.0, 0.0, 3.0, 0.0, 2.0,  0.0, 2.0,    0.0])
        scales = np.array([1.0,  1.0, 1.0,     1.0,   1.0, 5.0,  1.0,  1.0,  1.0,  1.0,    1.0,    1.0,    1.0,     1.0, float('inf'), 1.0,  1.0,  2.0, 1.0, 4.0, 1.0, 1.0,  1.0, 1.0,    1.0])
        outs = np.array([rl.gamma.pdf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = gamma_pdf_ref(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.pdf(2.0, 1.0, 0.0, 3.0) == pytest.approx(rl.expon.pdf(2.0, 0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.pdf(3.0, 2.0, 0.0, 2.0) == pytest.approx(rl.chi2.pdf(3.0, 4.0), abs=abs_thresh, rel=rel_thresh)
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.pdf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.pdf(1.0, a, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.pdf(1.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.pdf(1.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.gamma.pdf(pl.Series([0.5, 2.0]), 1.5).to_list() == [
            rl.gamma.pdf(0.5, 1.5), rl.gamma.pdf(2.0, 1.5)
        ]
        assert rl.gamma.pdf(2.0, pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.pdf(2.0, 0.5), rl.gamma.pdf(2.0, 2.5)
        ]
        assert rl.gamma.pdf(pl.Series([0.5, 2.0]), pl.Series([0.5, 2.5]),
                            pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.pdf(0.5, 0.5, 0.0, 1.0), rl.gamma.pdf(2.0, 2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.pdf(pl.Series([0.5, 2.0]), pl.Series([1.5])).to_list() == [
            rl.gamma.pdf(0.5, 1.5), rl.gamma.pdf(2.0, 1.5)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.pdf(pl.Series("x", [0.5, 2.0]), 1.5).name == "x"
        assert rl.gamma.pdf(2.0, pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.pdf(pl.Series([0.5, 2.0]), 1.5).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.gamma.pdf(pl.Series([1, 2]), 1.5).to_list() == [
            rl.gamma.pdf(1.0, 1.5), rl.gamma.pdf(2.0, 1.5)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "a": [0.5, 2.5], "scale": [1.0, 2.0]})
        assert rl.gamma.pdf(frame["x"], frame["a"], 0.0, frame["scale"]).to_list() == [
            rl.gamma.pdf(0.5, 0.5, 0.0, 1.0), rl.gamma.pdf(2.0, 2.5, 0.0, 2.0)
        ]

        # Input Violations
        assert rl.gamma.pdf(pl.Series([2.0, None]), 1.5).to_list()[1] is None
        assert rl.gamma.pdf(2.0, pl.Series([1.5, None])).to_list()[1] is None
        assert rl.gamma.pdf(2.0, 1.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.gamma.pdf(2.0, 1.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.pdf(pl.Series([None, None]), 1.5).to_list())
        assert rl.gamma.pdf(pl.Series([2.0, float("inf")]), 1.5).to_list()[1] is None      # x not finite
        assert rl.gamma.pdf(pl.Series([2.0, float("nan")]), 1.5).to_list()[1] is None      # x not finite
        assert rl.gamma.pdf(2.0, pl.Series([1.5, 0.0])).to_list()[1] is None               # a <= 0
        assert rl.gamma.pdf(2.0, pl.Series([1.5, -1.0])).to_list()[1] is None              # a <= 0
        assert rl.gamma.pdf(2.0, pl.Series([1.5, float("inf")])).to_list()[1] is None      # a not finite
        assert rl.gamma.pdf(2.0, 1.5, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.gamma.pdf(2.0, 1.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.gamma.pdf(2.0, 1.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.gamma.pdf(2.0, 1.5, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Below the support is a value, not a violation
        assert rl.gamma.pdf(pl.Series([-1.0, 2.0]), 1.5).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.pdf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.pdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([0.5, 2.5]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.pdf(0.5, 0.5, 0.0, 1.0), rl.gamma.pdf(2.0, 2.5, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.pdf("x", "a", "loc", "scale"))
        assert out.columns == ["x", "a", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.pdf(pl.col("x"), pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.gamma.pdf("x", 1.5))
            .collect())["result"].to_list() == [rl.gamma.pdf(0.5, 1.5), rl.gamma.pdf(2.0, 1.5)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.5, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.gamma.pdf("x", 1.5, "loc"))
            .collect())["result"].to_list() == [rl.gamma.pdf(0.5, 1.5), rl.gamma.pdf(2.0, 1.5, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), None]})
            .select(result = expr.stats.gamma.pdf("x", 1.5))
            .collect())["result"].to_list() == [rl.gamma.pdf(0.5, 1.5), None, None]
        assert (pl.LazyFrame({"a": [1.5, 0.0, -1.0, None]})
            .select(result = expr.stats.gamma.pdf(2.0, "a"))
            .collect())["result"].to_list() == [rl.gamma.pdf(2.0, 1.5), None, None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, float("nan")]})
            .select(result = expr.stats.gamma.pdf(2.0, 1.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.gamma.pdf(2.0, 1.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.gamma.pdf("x", 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- GAMMA.CDF(x, a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaCDF:
    def test_01(self):
        xs     = np.array([2.0, 3.0, 5.0, 1.0, 4.0, 0.7,  12.0, 0.0, -3.0, 8.0, 3.3, 100.0, 0.2, 6.0,  20.0])
        a_s    = np.array([1.0, 2.0, 1.5, 0.75, 1.25, 3.85, 1.5, 1.0, 2.0, 0.25, 2.5, 1.0,  1.5, 5.0,  10.0])
        locs   = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0,   0.0, 0.0, -5.0, 0.0, 0.5,   0.0, 0.0, 0.0,  0.0])
        scales = np.array([1.0, 1.0, 2.0, 1.0, 1.0, 1.0,   1.0, 5.0,  2.0, 3.0, 1.7,  0.01, 1.0, 4.0,  1.0])
        outs = np.array([rl.gamma.cdf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = sc.gamma.cdf(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.cdf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = sc.gamma.cdf(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, 1e6,  1e-6, 0.5,  200.0, 0.001, 1e-3, 1e-4, 900.0,  2000.0, 5000.0])
        a_s    = np.array([12.5, 2.5,  50.0, 0.25,   1.25, 25.0, 5e-4, 5e-5, 1000.0, 2000.0, 5000.0])
        locs   = np.array([ 0.0, 0.0,   0.0, 0.0,    0.0,   0.0,  0.0,  0.0,   0.0,     0.0,    0.0])
        scales = np.array([ 1.0, 1e6,   1.0, 1.0,    1.0,   1.0,  1.0,  1.0,   1.0,     1.0,    1.0])
        outs = np.array([rl.gamma.cdf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = sc.gamma.cdf(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Complement relationship with the survival function
        assert rl.gamma.cdf(7.5, 2.0) == pytest.approx(1.0 - rl.gamma.sf(7.5, 2.0), abs=abs_thresh, rel=rel_thresh)
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.cdf(2.0, 1.0, 0.0, 3.0) == pytest.approx(rl.expon.cdf(2.0, 0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.cdf(3.0, 2.0, 0.0, 2.0) == pytest.approx(rl.chi2.cdf(3.0, 4.0), abs=abs_thresh, rel=rel_thresh)
        # At/below the lower support F(x) = 0
        assert rl.gamma.cdf(0.0, 1.5) == 0.0
        assert rl.gamma.cdf(-5.0, 1.0) == 0.0
        assert rl.gamma.cdf(2.0, 2.5, 2.0, 1.0) == 0.0
        # Degenerate scale = +inf collapses to the lower support (z = 0)
        assert rl.gamma.cdf(1.0, 1.5, 0.0, float('inf')) == 0.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.cdf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.cdf(1.0, a, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.cdf(1.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.cdf(1.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.gamma.cdf(pl.Series([0.5, 2.0]), 1.5).to_list() == [
            rl.gamma.cdf(0.5, 1.5), rl.gamma.cdf(2.0, 1.5)
        ]
        assert rl.gamma.cdf(2.0, pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.cdf(2.0, 0.5), rl.gamma.cdf(2.0, 2.5)
        ]
        assert rl.gamma.cdf(pl.Series([0.5, 2.0]), pl.Series([0.5, 2.5]),
                            pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.cdf(0.5, 0.5, 0.0, 1.0), rl.gamma.cdf(2.0, 2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.cdf(pl.Series([0.5, 2.0]), pl.Series([1.5])).to_list() == [
            rl.gamma.cdf(0.5, 1.5), rl.gamma.cdf(2.0, 1.5)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.cdf(pl.Series("x", [0.5, 2.0]), 1.5).name == "x"
        assert rl.gamma.cdf(2.0, pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.cdf(pl.Series([0.5, 2.0]), 1.5).dtype == pl.Float64

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "a": [0.5, 2.5]})
        assert rl.gamma.cdf(frame["x"], frame["a"]).to_list() == [
            rl.gamma.cdf(0.5, 0.5), rl.gamma.cdf(2.0, 2.5)
        ]

        # `cdf` and `sf` still sum to 1 across a Series
        s = pl.Series([0.5, 2.0, 7.0])
        assert (rl.gamma.cdf(s, 2.0) + rl.gamma.sf(s, 2.0)).to_list() == pytest.approx(
            [1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # Input Violations
        assert rl.gamma.cdf(pl.Series([2.0, None]), 1.5).to_list()[1] is None
        assert rl.gamma.cdf(2.0, pl.Series([1.5, None])).to_list()[1] is None
        assert rl.gamma.cdf(2.0, 1.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.gamma.cdf(2.0, 1.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.cdf(pl.Series([None, None]), 1.5).to_list())
        assert rl.gamma.cdf(pl.Series([2.0, float("inf")]), 1.5).to_list()[1] is None      # x not finite
        assert rl.gamma.cdf(pl.Series([2.0, float("nan")]), 1.5).to_list()[1] is None      # x not finite
        assert rl.gamma.cdf(2.0, pl.Series([1.5, 0.0])).to_list()[1] is None               # a <= 0
        assert rl.gamma.cdf(2.0, pl.Series([1.5, float("inf")])).to_list()[1] is None      # a not finite
        assert rl.gamma.cdf(2.0, 1.5, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.gamma.cdf(2.0, 1.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None    # scale <= 0
        assert rl.gamma.cdf(2.0, 1.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the whole mass moves right
        assert rl.gamma.cdf(2.0, 1.5, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Below the support is a value, not a violation
        assert rl.gamma.cdf(pl.Series([-1.0, 2.0]), 1.5).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.cdf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.cdf(pl.Series([0.5, 2.0, 7.0]), pl.Series([0.5, 2.5]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.cdf(0.5, 0.5, 0.0, 1.0), rl.gamma.cdf(2.0, 2.5, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.cdf("x", "a", "loc", "scale"))
        assert out.columns == ["x", "a", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.cdf(pl.col("x"), pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.gamma.cdf("x", 1.5))
            .collect())["result"].to_list() == [rl.gamma.cdf(0.5, 1.5), rl.gamma.cdf(2.0, 1.5)]

        # `cdf` is non-decreasing along a column
        out = (pl.LazyFrame({"x": [i / 10 for i in range(100)]})
            .select(result = expr.stats.gamma.cdf("x", 2.0))
            .collect())["result"].to_list()
        assert all(b >= a for a, b in zip(out, out[1:]))

        # `cdf + sf == 1` inside a single query
        out = (pl.LazyFrame({"x": [0.5, 2.0, 7.0]})
            .select(total = expr.stats.gamma.cdf("x", 2.0) + expr.stats.gamma.sf("x", 2.0))
            .collect())["total"].to_list()
        assert out == pytest.approx([1.0, 1.0, 1.0], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), None]})
            .select(result = expr.stats.gamma.cdf("x", 1.5))
            .collect())["result"].to_list() == [rl.gamma.cdf(0.5, 1.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.gamma.cdf("x", 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- GAMMA.SF(x, a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaSF:
    def test_01(self):
        xs     = np.array([2.0, 3.0, 5.0, 1.0, 4.0, 0.7,  12.0, 0.0, -3.0, 8.0, 3.3, 100.0, 0.2, 6.0,  20.0])
        a_s    = np.array([1.0, 2.0, 1.5, 0.75, 1.25, 3.85, 1.5, 1.0, 2.0, 0.25, 2.5, 1.0,  1.5, 5.0,  10.0])
        locs   = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0,   0.0, 0.0, -5.0, 0.0, 0.5,   0.0, 0.0, 0.0,  0.0])
        scales = np.array([1.0, 1.0, 2.0, 1.0, 1.0, 1.0,   1.0, 5.0,  2.0, 3.0, 1.7,  0.01, 1.0, 4.0,  1.0])
        outs = np.array([rl.gamma.sf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = sc.gamma.sf(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.sf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = sc.gamma.sf(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, 1e6,  1e-6, 0.5,  200.0, 0.001, 1e-3, 1e-4, 1100.0, 2000.0, 5000.0])
        a_s    = np.array([12.5, 2.5,  50.0, 0.25,   1.25, 25.0, 5e-4, 5e-5, 1000.0, 2000.0, 5000.0])
        locs   = np.array([ 0.0, 0.0,   0.0, 0.0,    0.0,   0.0,  0.0,  0.0,   0.0,    0.0,     0.0])
        scales = np.array([ 1.0, 1e6,   1.0, 1.0,    1.0,   1.0,  1.0,  1.0,   1.0,    1.0,     1.0])
        outs = np.array([rl.gamma.sf(x, a, loc, scale) for (x, a, loc, scale) in zip(xs, a_s, locs, scales)])
        refs = sc.gamma.sf(xs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Complement relationship with the cumulative distribution function
        assert rl.gamma.sf(7.5, 2.0) == pytest.approx(1.0 - rl.gamma.cdf(7.5, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Far upper tail computed directly stays accurate (does not clamp to 0)
        assert rl.gamma.sf(200.0, 2.0) > 0.0
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.sf(2.0, 1.0, 0.0, 3.0) == pytest.approx(rl.expon.sf(2.0, 0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.sf(3.0, 2.0, 0.0, 2.0) == pytest.approx(rl.chi2.sf(3.0, 4.0), abs=abs_thresh, rel=rel_thresh)
        # At/below the lower support S(x) = 1
        assert rl.gamma.sf(0.0, 1.5) == 1.0
        assert rl.gamma.sf(-5.0, 1.0) == 1.0
        assert rl.gamma.sf(2.0, 2.5, 2.0, 1.0) == 1.0
        # Degenerate scale = +inf collapses to the lower support (z = 0)
        assert rl.gamma.sf(1.0, 1.5, 0.0, float('inf')) == 1.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.sf(x, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.sf(1.0, a, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.sf(1.0, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.sf(1.0, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.gamma.sf(pl.Series([0.5, 2.0]), 1.5).to_list() == [
            rl.gamma.sf(0.5, 1.5), rl.gamma.sf(2.0, 1.5)
        ]
        assert rl.gamma.sf(2.0, pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.sf(2.0, 0.5), rl.gamma.sf(2.0, 2.5)
        ]
        assert rl.gamma.sf(pl.Series([0.5, 2.0]), pl.Series([0.5, 2.5]),
                           pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.sf(0.5, 0.5, 0.0, 1.0), rl.gamma.sf(2.0, 2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.sf(pl.Series([0.5, 2.0]), pl.Series([1.5])).to_list() == [
            rl.gamma.sf(0.5, 1.5), rl.gamma.sf(2.0, 1.5)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.sf(pl.Series("x", [0.5, 2.0]), 1.5).name == "x"
        assert rl.gamma.sf(2.0, pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.sf(pl.Series([0.5, 2.0]), 1.5).dtype == pl.Float64

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 2.0], "a": [0.5, 2.5]})
        assert rl.gamma.sf(frame["x"], frame["a"]).to_list() == [
            rl.gamma.sf(0.5, 0.5), rl.gamma.sf(2.0, 2.5)
        ]

        # Input Violations
        assert rl.gamma.sf(pl.Series([2.0, None]), 1.5).to_list()[1] is None
        assert rl.gamma.sf(2.0, pl.Series([1.5, None])).to_list()[1] is None
        assert rl.gamma.sf(2.0, 1.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.gamma.sf(2.0, 1.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.sf(pl.Series([None, None]), 1.5).to_list())
        assert rl.gamma.sf(pl.Series([2.0, float("inf")]), 1.5).to_list()[1] is None      # x not finite
        assert rl.gamma.sf(pl.Series([2.0, float("nan")]), 1.5).to_list()[1] is None      # x not finite
        assert rl.gamma.sf(2.0, pl.Series([1.5, 0.0])).to_list()[1] is None               # a <= 0
        assert rl.gamma.sf(2.0, pl.Series([1.5, float("inf")])).to_list()[1] is None      # a not finite
        assert rl.gamma.sf(2.0, 1.5, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.gamma.sf(2.0, 1.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0
        assert rl.gamma.sf(2.0, 1.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the whole mass moves right
        assert rl.gamma.sf(2.0, 1.5, 0.0, pl.Series([float("inf")])).to_list() == [1.0]

        # Below the support is a value, not a violation
        assert rl.gamma.sf(pl.Series([-1.0, 2.0]), 1.5).to_list()[0] == 1.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.sf(2.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.sf(pl.Series([0.5, 2.0, 7.0]), pl.Series([0.5, 2.5]))

    def test_09(self):
        data = {"x": [0.5, 2.0], "a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.sf(0.5, 0.5, 0.0, 1.0), rl.gamma.sf(2.0, 2.5, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.sf("x", "a", "loc", "scale"))
        assert out.columns == ["x", "a", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.sf(pl.col("x"), pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.gamma.sf("x", 1.5))
            .collect())["result"].to_list() == [rl.gamma.sf(0.5, 1.5), rl.gamma.sf(2.0, 1.5)]

        # `sf` is non-increasing along a column, and keeps precision in the far tail
        out = (pl.LazyFrame({"x": [i / 10 for i in range(100)]})
            .select(result = expr.stats.gamma.sf("x", 2.0))
            .collect())["result"].to_list()
        assert all(b <= a for a, b in zip(out, out[1:]))
        assert (pl.LazyFrame({"x": [200.0, 400.0]})
            .select(result = expr.stats.gamma.sf("x", 2.0))
            .collect())["result"].to_list() == [rl.gamma.sf(200.0, 2.0), rl.gamma.sf(400.0, 2.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("nan"), None]})
            .select(result = expr.stats.gamma.sf("x", 1.5))
            .collect())["result"].to_list() == [rl.gamma.sf(0.5, 1.5), None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 10 for i in range(200)]}) \
            .select(result = expr.stats.gamma.sf("x", 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- GAMMA.PPF(q, a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaPPF:
    def test_01(self):
        qs     = np.array([0.5, 0.95, 0.05, 0.99, 0.5, 0.975, 0.5, 0.9,  0.1, 0.5,  0.5,   0.025, 0.5, 0.995, 0.5])
        a_s    = np.array([1.0, 0.5,  1.5,  5.0,  1.5, 2.0,   1.25, 3.85, 0.25, 10.0, 50.0, 1.0,   2.5, 7.5,  0.025])
        locs   = np.array([0.0, 0.0,  0.0,  0.0,  1.0, 0.0,   0.0, 0.0,  0.0, 0.0,  0.0,   5.0,   0.5, 0.0,   1000.0])
        scales = np.array([1.0, 1.0,  1.0,  1.0,  2.0, 0.5,   1.0, 1.0,  3.0, 1.0,  1.0,   2.0,   1.7, 4.0,   100.0])
        outs = np.array([rl.gamma.ppf(q, a, loc, scale) for (q, a, loc, scale) in zip(qs, a_s, locs, scales)])
        refs = sc.gamma.ppf(qs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.ppf(q, a, loc, scale) for (q, a, loc, scale) in zip(qs, a_s, locs, scales)])
        refs = sc.gamma.ppf(qs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999, 0.5,  1e-6, 0.5,   0.5,    1e-4, 0.999999, 0.5,    0.9,    0.01,    1 - 1e-12])
        a_s    = np.array([2.5,   2.5,       5.0,  5.0,     0.25, 5e-7, 0.025, 50.0,   1.25, 500.0,    1000.0, 2500.0, 0.25,    1.5])
        locs   = np.array([0.0,   0.0,       0.0,  0.0,     1e6,  1e6, -1e6,   1000.0, 0.0,  0.0,      0.0,    0.0,    -1000.0, 0.0])
        scales = np.array([1.0,   1.0,       1.0,  1.0,     1e-6, 1e-6, 1e6,   100.0,  1.0,  1.0,      1.0,    1.0,    100.0,   1.0])
        outs = np.array([rl.gamma.ppf(q, a, loc, scale) for (q, a, loc, scale) in zip(qs, a_s, locs, scales)])
        refs = sc.gamma.ppf(qs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Round-trip against the CDF: F(F^{-1}(q)) = q
        for q, a in [(0.7, 2.0), (0.05, 5.0), (0.999, 1.0), (0.3, 0.25)]:
            assert rl.gamma.cdf(rl.gamma.ppf(q, a), a) == pytest.approx(q, abs=default_abs_thresh, rel=rel_thresh)
        # Complement relationship with the inverse survival function: F^{-1}(q) = S^{-1}(1 - q)
        assert rl.gamma.ppf(0.9, 2.0) == pytest.approx(rl.gamma.isf(0.1, 2.0), abs=abs_thresh, rel=rel_thresh)
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.ppf(0.7, 1.0, 0.0, 3.0) == pytest.approx(rl.expon.ppf(0.7, 0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.ppf(0.7, 2.0, 0.0, 2.0) == pytest.approx(rl.chi2.ppf(0.7, 4.0), abs=abs_thresh, rel=rel_thresh)
        # Boundaries of the probability range
        assert rl.gamma.ppf(0.0, 1.5) == 0.0
        assert rl.gamma.ppf(0.0, 1.0, 7.0, 1.0) == 7.0
        assert rl.gamma.ppf(1.0, 1.5) == float('inf')
        # Degenerate scale = +inf
        assert rl.gamma.ppf(0.5, 1.5, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.ppf(q, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.ppf(0.5, a, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.ppf(0.5, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.ppf(0.5, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.gamma.ppf(pl.Series([0.1, 0.9]), 1.5).to_list() == [
            rl.gamma.ppf(0.1, 1.5), rl.gamma.ppf(0.9, 1.5)
        ]
        assert rl.gamma.ppf(0.5, pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.ppf(0.5, 0.5), rl.gamma.ppf(0.5, 2.5)
        ]
        assert rl.gamma.ppf(pl.Series([0.1, 0.9]), pl.Series([0.5, 2.5]),
                            pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.ppf(0.1, 0.5, 0.0, 1.0), rl.gamma.ppf(0.9, 2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.ppf(pl.Series([0.1, 0.9]), pl.Series([1.5])).to_list() == [
            rl.gamma.ppf(0.1, 1.5), rl.gamma.ppf(0.9, 1.5)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.ppf(pl.Series("q", [0.1, 0.9]), 1.5).name == "q"
        assert rl.gamma.ppf(0.5, pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.ppf(pl.Series([0.1, 0.9]), 1.5).dtype == pl.Float64

        # `ppf` inverts `cdf` across a Series
        s = pl.Series([0.5, 2.0, 7.0])
        assert rl.gamma.ppf(rl.gamma.cdf(s, 2.0), 2.0).to_list() == pytest.approx(
            s.to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # The boundaries of [0; 1] are values: q = 0 is `loc`, q = 1 is +inf
        assert rl.gamma.ppf(pl.Series([0.0]), 2.5, 3.0).to_list() == [3.0]
        assert np.isinf(rl.gamma.ppf(pl.Series([1.0]), 2.5).to_list()[0])

        # Input Violations
        assert rl.gamma.ppf(pl.Series([0.5, None]), 1.5).to_list()[1] is None
        assert rl.gamma.ppf(0.5, pl.Series([1.5, None])).to_list()[1] is None
        assert rl.gamma.ppf(0.5, 1.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.gamma.ppf(0.5, 1.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.ppf(pl.Series([None, None]), 1.5).to_list())
        assert rl.gamma.ppf(pl.Series([0.5, 1.1]), 1.5).to_list()[1] is None               # q outside [0; 1]
        assert rl.gamma.ppf(pl.Series([0.5, -0.1]), 1.5).to_list()[1] is None              # q outside [0; 1]
        assert rl.gamma.ppf(pl.Series([0.5, float("nan")]), 1.5).to_list()[1] is None      # q not a number
        assert rl.gamma.ppf(0.5, pl.Series([1.5, 0.0])).to_list()[1] is None               # a <= 0
        assert rl.gamma.ppf(0.5, pl.Series([1.5, float("inf")])).to_list()[1] is None      # a not finite
        assert rl.gamma.ppf(0.5, 1.5, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.gamma.ppf(0.5, 1.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.gamma.ppf(0.5, 1.5, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.ppf(1.1, 1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.ppf(pl.Series([0.1, 0.5, 0.9]), pl.Series([0.5, 2.5]))

    def test_09(self):
        data = {"q": [0.1, 0.9], "a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.ppf(0.1, 0.5, 0.0, 1.0), rl.gamma.ppf(0.9, 2.5, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.ppf("q", "a", "loc", "scale"))
        assert out.columns == ["q", "a", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.ppf(pl.col("q"), pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # +inf survives the plugin boundary as a value, it is not turned into a null
        out = (pl.LazyFrame({"q": [0.5, 1.0, 1.1, None]})
            .select(result = expr.stats.gamma.ppf("q", 2.5))
            .collect())["result"].to_list()
        assert out[0] == rl.gamma.ppf(0.5, 2.5)
        assert np.isinf(out[1])
        assert out[2] is None
        assert out[3] is None

        # `ppf` inverts `cdf` inside a single query
        out = (pl.LazyFrame({"x": [i / 4 for i in range(1, 40)]})
            .select(x = pl.col("x"), c = expr.stats.gamma.cdf("x", 2.0))
            .select(x = pl.col("x"), back = expr.stats.gamma.ppf("c", 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # `loc` shifts the quantile, row by row
        assert (pl.LazyFrame({"loc": [0.0, 10.0]})
            .select(result = expr.stats.gamma.ppf(0.5, 2.0, "loc"))
            .collect())["result"].to_list() == [rl.gamma.ppf(0.5, 2.0), rl.gamma.ppf(0.5, 2.0, 10.0)]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.gamma.ppf("q", 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- GAMMA.ISF(q, a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaISF:
    def test_01(self):
        qs     = np.array([0.5, 0.05, 0.95, 0.01, 0.5, 0.025, 0.5, 0.1,  0.9, 0.5,  0.5,   0.975, 0.5, 0.005, 0.5])
        a_s    = np.array([1.0, 0.5,  1.5,  5.0,  1.5, 2.0,   1.25, 3.85, 0.25, 10.0, 50.0, 1.0,   2.5, 7.5,  0.025])
        locs   = np.array([0.0, 0.0,  0.0,  0.0,  1.0, 0.0,   0.0, 0.0,  0.0, 0.0,  0.0,   5.0,   0.5, 0.0,   1000.0])
        scales = np.array([1.0, 1.0,  1.0,  1.0,  2.0, 0.5,   1.0, 1.0,  3.0, 1.0,  1.0,   2.0,   1.7, 4.0,   100.0])
        outs = np.array([rl.gamma.isf(q, a, loc, scale) for (q, a, loc, scale) in zip(qs, a_s, locs, scales)])
        refs = sc.gamma.isf(qs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(404)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.isf(q, a, loc, scale) for (q, a, loc, scale) in zip(qs, a_s, locs, scales)])
        refs = sc.gamma.isf(qs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([1e-15, 1 - 1e-15, 1e-6, 0.99999, 0.5,  1e-6, 0.5,   0.5,    1e-4, 1e-12,  0.5,    0.5,    0.99,    1e-13])
        a_s    = np.array([2.5,   2.5,       5.0,  5.0,     0.25, 5e-7, 0.025, 50.0,   1.25, 500.0,  1000.0, 2500.0, 0.25,    1.5])
        locs   = np.array([0.0,   0.0,       0.0,  0.0,     1e6,  1e6, -1e6,   1000.0, 0.0,  0.0,    0.0,    0.0,    -1000.0, 0.0])
        scales = np.array([1.0,   1.0,       1.0,  1.0,     1e-6, 1e-6, 1e6,   100.0,  1.0,  1.0,    1.0,    1.0,    100.0,   1.0])
        outs = np.array([rl.gamma.isf(q, a, loc, scale) for (q, a, loc, scale) in zip(qs, a_s, locs, scales)])
        refs = sc.gamma.isf(qs, a_s, loc=locs, scale=scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Round-trip against the SF: S(S^{-1}(q)) = q
        for q, a in [(0.3, 2.0), (0.05, 5.0), (0.001, 1.0), (0.7, 0.25)]:
            assert rl.gamma.sf(rl.gamma.isf(q, a), a) == pytest.approx(q, abs=default_abs_thresh, rel=rel_thresh)
        # Far upper tail: ISF keeps full precision where PPF(1 - q) would lose it
        assert rl.gamma.isf(1e-12, 1.5) == pytest.approx(sc.gamma.isf(1e-12, 1.5), abs=abs_thresh, rel=rel_thresh)
        # Complement relationship with the percent-point function: S^{-1}(q) = F^{-1}(1 - q)
        assert rl.gamma.isf(0.1, 2.0) == pytest.approx(rl.gamma.ppf(0.9, 2.0), abs=abs_thresh, rel=rel_thresh)
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.isf(0.3, 1.0, 0.0, 3.0) == pytest.approx(rl.expon.isf(0.3, 0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.isf(0.3, 2.0, 0.0, 2.0) == pytest.approx(rl.chi2.isf(0.3, 4.0), abs=abs_thresh, rel=rel_thresh)
        # Boundaries of the probability range
        assert rl.gamma.isf(1.0, 1.5) == 0.0
        assert rl.gamma.isf(1.0, 1.0, 7.0, 1.0) == 7.0
        assert rl.gamma.isf(0.0, 1.5) == float('inf')
        # Degenerate scale = +inf
        assert rl.gamma.isf(0.5, 1.5, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.isf(q, 2.0, 0.0, 1.0)
 
    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.isf(0.5, a, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.isf(0.5, 2.0, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.isf(0.5, 2.0, 0.0, scale)

    def test_08(self):
        # Multiple Polars Series
        assert rl.gamma.isf(pl.Series([0.1, 0.9]), 1.5).to_list() == [
            rl.gamma.isf(0.1, 1.5), rl.gamma.isf(0.9, 1.5)
        ]
        assert rl.gamma.isf(0.5, pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.isf(0.5, 0.5), rl.gamma.isf(0.5, 2.5)
        ]
        assert rl.gamma.isf(pl.Series([0.1, 0.9]), pl.Series([0.5, 2.5]),
                            pl.Series([0.0, -1.0]), pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.isf(0.1, 0.5, 0.0, 1.0), rl.gamma.isf(0.9, 2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.isf(pl.Series([0.1, 0.9]), pl.Series([1.5])).to_list() == [
            rl.gamma.isf(0.1, 1.5), rl.gamma.isf(0.9, 1.5)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.isf(pl.Series("q", [0.1, 0.9]), 1.5).name == "q"
        assert rl.gamma.isf(0.5, pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.isf(pl.Series([0.1, 0.9]), 1.5).dtype == pl.Float64

        # `isf` inverts `sf` across a Series, and mirrors `ppf(1 - q)`
        s = pl.Series([0.5, 2.0, 7.0])
        assert rl.gamma.isf(rl.gamma.sf(s, 2.0), 2.0).to_list() == pytest.approx(
            s.to_list(), abs=default_abs_thresh, rel=default_rel_thresh)
        assert rl.gamma.isf(pl.Series([0.1, 0.9]), 2.0).to_list() == pytest.approx(
            [rl.gamma.ppf(0.9, 2.0), rl.gamma.ppf(0.1, 2.0)],
            abs=default_abs_thresh, rel=default_rel_thresh)

        # The boundaries of [0; 1] are values: q = 1 is `loc`, q = 0 is +inf
        assert rl.gamma.isf(pl.Series([1.0]), 2.5, 3.0).to_list() == [3.0]
        assert np.isinf(rl.gamma.isf(pl.Series([0.0]), 2.5).to_list()[0])

        # Input Violations
        assert rl.gamma.isf(pl.Series([0.5, None]), 1.5).to_list()[1] is None
        assert rl.gamma.isf(0.5, pl.Series([1.5, None])).to_list()[1] is None
        assert rl.gamma.isf(0.5, 1.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.gamma.isf(0.5, 1.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.isf(pl.Series([None, None]), 1.5).to_list())
        assert rl.gamma.isf(pl.Series([0.5, 1.1]), 1.5).to_list()[1] is None               # q outside [0; 1]
        assert rl.gamma.isf(pl.Series([0.5, -0.1]), 1.5).to_list()[1] is None              # q outside [0; 1]
        assert rl.gamma.isf(pl.Series([0.5, float("nan")]), 1.5).to_list()[1] is None      # q not a number
        assert rl.gamma.isf(0.5, pl.Series([1.5, 0.0])).to_list()[1] is None               # a <= 0
        assert rl.gamma.isf(0.5, pl.Series([1.5, float("inf")])).to_list()[1] is None      # a not finite
        assert rl.gamma.isf(0.5, 1.5, pl.Series([0.0, float("inf")])).to_list()[1] is None # loc not finite
        assert rl.gamma.isf(0.5, 1.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None     # scale <= 0

        # `scale = +inf` is a value, not a violation: every interior quantile is +inf
        assert np.isinf(rl.gamma.isf(0.5, 1.5, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.isf(1.1, 1.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.isf(pl.Series([0.1, 0.5, 0.9]), pl.Series([0.5, 2.5]))

    def test_09(self):
        data = {"q": [0.1, 0.9], "a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.isf(0.1, 0.5, 0.0, 1.0), rl.gamma.isf(0.9, 2.5, -1.0, 2.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.isf("q", "a", "loc", "scale"))
        assert out.columns == ["q", "a", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.isf(pl.col("q"), pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # +inf survives the plugin boundary as a value, it is not turned into a null
        out = (pl.LazyFrame({"q": [0.5, 0.0, -0.1, None]})
            .select(result = expr.stats.gamma.isf("q", 2.5))
            .collect())["result"].to_list()
        assert out[0] == rl.gamma.isf(0.5, 2.5)
        assert np.isinf(out[1])
        assert out[2] is None
        assert out[3] is None

        # `isf` inverts `sf` inside a single query, deep into the upper tail
        out = (pl.LazyFrame({"x": [i / 2 for i in range(1, 100)]})
            .select(x = pl.col("x"), s = expr.stats.gamma.sf("x", 2.0))
            .select(x = pl.col("x"), back = expr.stats.gamma.isf("s", 2.0))
            .collect())
        assert out["back"].to_list() == pytest.approx(
            out["x"].to_list(), abs=default_abs_thresh, rel=default_rel_thresh)

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"q": [i / 100 for i in range(1, 100)]}) \
            .select(result = expr.stats.gamma.isf("q", 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- GAMMA.MEDIAN(a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaMedian:
    def test_01(self):
        a_s    = np.array([0.25, 0.5, 0.75, 1.0, 1.25,  2.5,  5.0,  15.0, 50.0])
        locs   = np.array([0.0,  1.0, 0.0,  5.0, -10.0, 1000.0, 0.0,  0.0,   3.7])
        scales = np.array([1.0,  1.0, 2.0,  0.5,  1.0,   10.0, 1e-6,  1e6,   2.1])
        outs = np.array([rl.gamma.median(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.median(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(505)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.median(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.median(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        a_s    = np.array([ 2.5,   2.5, 0.25, 50.0, 1.0,     1.5, 5e2, 5e5, 5e-4, 5e-7])
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300, 10, 10, 10, 10])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0, 2, 2, 2, 2])
        outs = np.array([rl.gamma.median(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.median(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # The median is the 0.5-quantile: median = ppf(0.5)
        assert rl.gamma.median(2.0, 1.0, 2.0) == pytest.approx(rl.gamma.ppf(0.5, 2.0, 1.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # Round-trip against the CDF: F(median) = 0.5
        for a in [0.25, 1.0, 2.0, 5.0]:
            assert rl.gamma.cdf(rl.gamma.median(a), a) == pytest.approx(0.5, abs=default_abs_thresh, rel=rel_thresh)
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.median(1.0, 0.0, 3.0) == pytest.approx(rl.expon.median(0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.median(2.0, 0.0, 2.0) == pytest.approx(rl.chi2.median(4.0), abs=abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf pushes the quantile to +inf (support [loc, +inf))
        assert rl.gamma.median(1.5, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.median(a, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.median(2.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.median(2.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.gamma.median(pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.median(0.5), rl.gamma.median(2.5)
        ]
        assert rl.gamma.median(pl.Series([0.5, 2.5]), pl.Series([0.0, -1.0]),
                               pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.median(0.5, 0.0, 1.0), rl.gamma.median(2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.median(pl.Series([0.5, 2.5]), pl.Series([2.0])).to_list() == [
            rl.gamma.median(0.5, 2.0), rl.gamma.median(2.5, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.median(pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.median(2.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.gamma.median(pl.Series([0.5, 2.5])).dtype == pl.Float64

        # The median is `ppf(0.5)` row by row
        assert rl.gamma.median(pl.Series([0.5, 2.5]), 2.0, 3.0).to_list() == \
               rl.gamma.ppf(0.5, pl.Series([0.5, 2.5]), 2.0, 3.0).to_list()

        # Input Violations
        assert rl.gamma.median(pl.Series([2.5, None])).to_list()[1] is None
        assert rl.gamma.median(2.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.gamma.median(2.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.median(pl.Series([None, None])).to_list())
        assert rl.gamma.median(pl.Series([2.5, 0.0])).to_list()[1] is None                # a <= 0
        assert rl.gamma.median(pl.Series([2.5, -1.0])).to_list()[1] is None               # a <= 0
        assert rl.gamma.median(pl.Series([2.5, float("inf")])).to_list()[1] is None       # a not finite
        assert rl.gamma.median(2.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.gamma.median(2.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.gamma.median(2.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.median(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.median(pl.Series([0.5, 2.5, 9.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.median(0.5, 0.0, 1.0), rl.gamma.median(2.5, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.median("a", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.median(pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression agrees with `ppf(0.5)` inside a single query
        out = (pl.LazyFrame({"a": [0.5, 2.5, 10.0]})
            .select(m = expr.stats.gamma.median("a"), p = expr.stats.gamma.ppf(0.5, "a"))
            .collect())
        assert out["m"].to_list() == out["p"].to_list()

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.5, 0.0, None]})
            .select(result = expr.stats.gamma.median("a"))
            .collect())["result"].to_list() == [rl.gamma.median(2.5), None, None]
        assert (pl.LazyFrame({"scale": [1.0, -1.0, None]})
            .select(result = expr.stats.gamma.median(2.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.gamma.median(2.5), None, None]
 
#-----------------------------------------------------------------------------#
# ---- GAMMA.MEAN(a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaMean:
    def test_01(self):
        a_s    = np.array([0.25, 0.5, 0.75, 1.0, 1.25,  2.5,  5.0,  15.0, 50.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, -10.0, 1000.0, 0.0,  0.0,   3.7])
        scales = np.array([2.0,  1.0, 2.0,  0.5,  1.0,   10.0, 1e-6,  1e6,   2.1])
        outs = np.array([rl.gamma.mean(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.mean(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(606)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.mean(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.mean(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        a_s    = np.array([ 2.5,   2.5,  1.0, 50.0, 0.25,   0.5, 5e2, 5e5, 5e-4, 5e-7])
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300, 10, 10, 10, 10])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0, 2, 2, 2, 2])
        outs = np.array([rl.gamma.mean(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.mean(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Closed form: E[X] = loc + a * scale
        assert rl.gamma.mean(3.5, 3.0, 2.0) == pytest.approx(3.0 + 3.5 * 2.0, abs=abs_thresh, rel=rel_thresh)
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.mean(1.0, 0.0, 3.0) == pytest.approx(rl.expon.mean(0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.mean(2.0, 0.0, 2.0) == pytest.approx(rl.chi2.mean(4.0), abs=abs_thresh, rel=rel_thresh)
        # Degenerate scale = +inf yields an infinite mean
        assert rl.gamma.mean(1.5, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.mean(a, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.mean(2.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.mean(2.5, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.gamma.mean(pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.mean(0.5), rl.gamma.mean(2.5)
        ]
        assert rl.gamma.mean(pl.Series([0.5, 2.5]), pl.Series([0.0, -1.0]),
                             pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.mean(0.5, 0.0, 1.0), rl.gamma.mean(2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.mean(pl.Series([0.5, 2.5]), pl.Series([2.0])).to_list() == [
            rl.gamma.mean(0.5, 2.0), rl.gamma.mean(2.5, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.mean(pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.mean(2.5, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.gamma.mean(pl.Series([0.5, 2.5])).dtype == pl.Float64

        # Closed form row by row: E[X] = loc + a * scale
        assert rl.gamma.mean(pl.Series([0.5, 2.5]), 2.0, 3.0).to_list() == pytest.approx(
            [2.0 + 0.5 * 3.0, 2.0 + 2.5 * 3.0], abs=abs_thresh, rel=rel_thresh)

        # An integer column is cast to Float64, it is not rejected
        assert rl.gamma.mean(pl.Series([1, 5])).to_list() == [
            rl.gamma.mean(1.0), rl.gamma.mean(5.0)
        ]

        # Input Violations
        assert rl.gamma.mean(pl.Series([2.5, None])).to_list()[1] is None
        assert rl.gamma.mean(2.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.gamma.mean(2.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.mean(pl.Series([None, None])).to_list())
        assert rl.gamma.mean(pl.Series([2.5, 0.0])).to_list()[1] is None                # a <= 0
        assert rl.gamma.mean(pl.Series([2.5, -1.0])).to_list()[1] is None               # a <= 0
        assert rl.gamma.mean(pl.Series([2.5, float("inf")])).to_list()[1] is None       # a not finite
        assert rl.gamma.mean(2.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.gamma.mean(2.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.gamma.mean(2.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.gamma.mean(2.5, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.mean(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.mean(pl.Series([0.5, 2.5, 9.0]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.mean(0.5, 0.0, 1.0), rl.gamma.mean(2.5, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.mean("a", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.mean(pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # The expression reproduces the closed form inside a query
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.mean("a", "loc", "scale")
                           - (pl.col("loc") + pl.col("a") * pl.col("scale")))
            .collect())["result"].to_list() == pytest.approx([0.0, 0.0], abs=abs_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.5, -1.0, None]})
            .select(result = expr.stats.gamma.mean("a"))
            .collect())["result"].to_list() == [rl.gamma.mean(2.5), None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.gamma.mean(2.5, "loc"))
            .collect())["result"].to_list() == [rl.gamma.mean(2.5), None, None]

#-----------------------------------------------------------------------------#
# ---- GAMMA.VAR(a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaVar:
    def test_01(self):
        a_s    = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5,  2.5, 5.0, 15.0, 50.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, 1.0,  0.0, -4.0,  2.0,  0.0,  10.0])
        scales = np.array([2.0,  1.0, 3.0,  0.5, 2.0,  1.0,  1.5,  4.0,  0.1, 100.0])
        outs = np.array([rl.gamma.var(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.var(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(707)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.var(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.var(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        a_s    = np.array([ 1.5,    1.5,   2.5, 25.0,  1.25,   1.25, 5e2, 5e5, 5e-4, 5e-7])
        locs   = np.array([ 0.0,    0.0,   0.0,  0.0,  1e10,  -1e10, 10, 10, 10, 10])
        scales = np.array([1e-150, 1e150,  1.0,  1.0,   1.0,    1.0, 2, 2, 2, 2])
        outs = np.array([rl.gamma.var(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.var(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Closed form: Var[X] = a * scale**2
        assert rl.gamma.var(3.5, 3.0, 2.0) == pytest.approx(3.5 * 2.0 ** 2, abs=abs_thresh, rel=rel_thresh)
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.var(1.0, 0.0, 3.0) == pytest.approx(rl.expon.var(0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.var(2.0, 0.0, 2.0) == pytest.approx(rl.chi2.var(4.0), abs=abs_thresh, rel=rel_thresh)
        # The variance is independent of the location parameter
        assert rl.gamma.var(2.5, 100.0, 2.0) == rl.gamma.var(2.5, -50.0, 2.0)
        # Degenerate scale = +inf yields an infinite variance
        assert rl.gamma.var(1.5, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.var(a, 0.0, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.var(2.5, 0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.gamma.var(pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.var(0.5), rl.gamma.var(2.5)
        ]
        assert rl.gamma.var(pl.Series([0.5, 2.5]), pl.Series([0.0, -1.0]),
                            pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.var(0.5, 0.0, 1.0), rl.gamma.var(2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.var(pl.Series([0.5, 2.5]), 0.0, pl.Series([2.0])).to_list() == [
            rl.gamma.var(0.5, 0.0, 2.0), rl.gamma.var(2.5, 0.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.var(pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.var(2.5, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.gamma.var(pl.Series([0.5, 2.5])).dtype == pl.Float64

        # Closed form row by row: Var[X] = a * scale**2
        assert rl.gamma.var(pl.Series([0.5, 2.5]), 0.0, 3.0).to_list() == pytest.approx(
            [0.5 * 9.0, 2.5 * 9.0], abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the variance and is not validated either, so a non-finite
        # `loc` is a value on both paths - unlike `mean`, which rejects it
        assert rl.gamma.var(2.5, pl.Series([0.0, float("inf")])).to_list() == [
            rl.gamma.var(2.5), rl.gamma.var(2.5)
        ]

        # ... but a *null* `loc` still nulls the row: null-in/null-out is a broadcast
        # rule, applied before the function ever sees the value
        assert rl.gamma.var(2.5, pl.Series([0.0, None])).to_list()[1] is None

        # Input Violations
        assert rl.gamma.var(pl.Series([2.5, None])).to_list()[1] is None
        assert rl.gamma.var(2.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.var(pl.Series([None, None])).to_list())
        assert rl.gamma.var(pl.Series([2.5, 0.0])).to_list()[1] is None              # a <= 0
        assert rl.gamma.var(pl.Series([2.5, -1.0])).to_list()[1] is None             # a <= 0
        assert rl.gamma.var(pl.Series([2.5, float("inf")])).to_list()[1] is None     # a not finite
        assert rl.gamma.var(2.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None    # scale <= 0
        assert rl.gamma.var(2.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None   # scale <= 0
        assert rl.gamma.var(2.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.gamma.var(2.5, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.var(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.var(pl.Series([0.5, 2.5, 9.0]), 0.0, pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.var(0.5, 0.0, 1.0), rl.gamma.var(2.5, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.var("a", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.var(pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0]})
            .select(result = expr.stats.gamma.var(2.5, "loc"))
            .collect())["result"].to_list() == [rl.gamma.var(2.5), rl.gamma.var(2.5)]

        # `std` is the square root of `var` inside a single query
        out = (pl.LazyFrame({"a": [0.5, 2.5, 10.0]})
            .select(v = expr.stats.gamma.var("a", 0.0, 3.0), s = expr.stats.gamma.std("a", 0.0, 3.0))
            .collect())
        assert out["v"].to_list() == pytest.approx(
            [s ** 2 for s in out["s"].to_list()], abs=abs_thresh, rel=rel_thresh)

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.5, 0.0, None]})
            .select(result = expr.stats.gamma.var("a"))
            .collect())["result"].to_list() == [rl.gamma.var(2.5), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, None]})
            .select(result = expr.stats.gamma.var(2.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.gamma.var(2.5), None, None]
 
#-----------------------------------------------------------------------------#
# ---- GAMMA.STD(a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaStd:
    def test_01(self):
        a_s    = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5,  2.5, 5.0, 15.0, 50.0])
        locs   = np.array([3.0, -2.0, 0.0,  5.0, 1.0,  0.0, -4.0,  2.0,  0.0,  10.0])
        scales = np.array([2.0,  1.0, 3.0,  0.5, 2.0,  1.0,  1.5,  4.0,  0.1, 100.0])
        outs = np.array([rl.gamma.std(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.std(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(808)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.std(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.std(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        a_s    = np.array([ 1.5,    1.5,   2.5, 25.0,  1.25,   1.25, 5e2, 5e5, 5e-4, 5e-7])
        locs   = np.array([ 0.0,    0.0,   0.0,  0.0,  1e10,  -1e10, 10, 10, 10, 10])
        scales = np.array([1e-300, 1e150,  1.0,  1.0,   1.0,    1.0, 2, 2, 2, 2])
        outs = np.array([rl.gamma.std(a, loc, scale) for (a, loc, scale) in zip(a_s, locs, scales)])
        refs = sc.gamma.std(a_s, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Closed form: Std[X] = scale * sqrt(a)
        assert rl.gamma.std(3.5, 3.0, 2.0) == pytest.approx(2.0 * np.sqrt(3.5), abs=abs_thresh, rel=rel_thresh)
        # The standard deviation is the square root of the variance
        assert rl.gamma.std(3.5, 0.0, 3.0) == pytest.approx(np.sqrt(rl.gamma.var(3.5, 0.0, 3.0)), abs=abs_thresh, rel=rel_thresh)
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.std(1.0, 0.0, 3.0) == pytest.approx(rl.expon.std(0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.std(2.0, 0.0, 2.0) == pytest.approx(rl.chi2.std(4.0), abs=abs_thresh, rel=rel_thresh)
        # The standard deviation is independent of the location parameter
        assert rl.gamma.std(2.5, 100.0, 2.0) == rl.gamma.std(2.5, -50.0, 2.0)
        # Degenerate scale = +inf yields an infinite standard deviation
        assert rl.gamma.std(1.5, 0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.std(a, 0.0, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.std(2.5, 0.0, scale)

    def test_06(self):
        # Multiple Polars Series
        assert rl.gamma.std(pl.Series([0.5, 2.5])).to_list() == [
            rl.gamma.std(0.5), rl.gamma.std(2.5)
        ]
        assert rl.gamma.std(pl.Series([0.5, 2.5]), pl.Series([0.0, -1.0]),
                            pl.Series([1.0, 2.0])).to_list() == [
            rl.gamma.std(0.5, 0.0, 1.0), rl.gamma.std(2.5, -1.0, 2.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.gamma.std(pl.Series([0.5, 2.5]), 0.0, pl.Series([2.0])).to_list() == [
            rl.gamma.std(0.5, 0.0, 2.0), rl.gamma.std(2.5, 0.0, 2.0)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.gamma.std(pl.Series("a", [0.5, 2.5])).name == "a"
        assert rl.gamma.std(2.5, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.gamma.std(pl.Series([0.5, 2.5])).dtype == pl.Float64

        # Closed form row by row: Std[X] = scale * sqrt(a)
        assert rl.gamma.std(pl.Series([0.5, 2.5]), 0.0, 3.0).to_list() == pytest.approx(
            [3.0 * np.sqrt(0.5), 3.0 * np.sqrt(2.5)], abs=abs_thresh, rel=rel_thresh)

        # ... and it is the square root of `var` across the Series
        assert rl.gamma.std(pl.Series([0.5, 2.5]), 0.0, 3.0).to_list() == pytest.approx(
            [np.sqrt(v) for v in rl.gamma.var(pl.Series([0.5, 2.5]), 0.0, 3.0).to_list()],
            abs=abs_thresh, rel=rel_thresh)

        # `loc` is not part of the standard deviation and is not validated either
        assert rl.gamma.std(2.5, pl.Series([0.0, float("inf")])).to_list() == [
            rl.gamma.std(2.5), rl.gamma.std(2.5)
        ]

        # ... but a *null* `loc` still nulls the row
        assert rl.gamma.std(2.5, pl.Series([0.0, None])).to_list()[1] is None

        # Input Violations
        assert rl.gamma.std(pl.Series([2.5, None])).to_list()[1] is None
        assert rl.gamma.std(2.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma.std(pl.Series([None, None])).to_list())
        assert rl.gamma.std(pl.Series([2.5, 0.0])).to_list()[1] is None              # a <= 0
        assert rl.gamma.std(pl.Series([2.5, -1.0])).to_list()[1] is None             # a <= 0
        assert rl.gamma.std(pl.Series([2.5, float("inf")])).to_list()[1] is None     # a not finite
        assert rl.gamma.std(2.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None    # scale <= 0
        assert rl.gamma.std(2.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None   # scale <= 0
        assert rl.gamma.std(2.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation
        assert np.isinf(rl.gamma.std(2.5, 0.0, pl.Series([float("inf")])).to_list()[0])

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.gamma.std(0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.std(pl.Series([0.5, 2.5, 9.0]), 0.0, pl.Series([1.0, 2.0]))

    def test_07(self):
        data = {"a": [0.5, 2.5], "loc": [0.0, -1.0], "scale": [1.0, 2.0]}
        want = [rl.gamma.std(0.5, 0.0, 1.0), rl.gamma.std(2.5, -1.0, 2.0)]

        out = pl.DataFrame(data).with_columns(
            result = expr.stats.gamma.std("a", "loc", "scale"))
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        assert (pl.LazyFrame(data)
            .select(result = expr.stats.gamma.std(pl.col("a"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # `loc` is ignored by the plugin exactly as it is by the eager form
        assert (pl.LazyFrame({"loc": [0.0, 1000.0]})
            .select(result = expr.stats.gamma.std(2.5, "loc"))
            .collect())["result"].to_list() == [rl.gamma.std(2.5), rl.gamma.std(2.5)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"a": [2.5, 0.0, None]})
            .select(result = expr.stats.gamma.std("a"))
            .collect())["result"].to_list() == [rl.gamma.std(2.5), None, None]
        assert (pl.LazyFrame({"scale": [1.0, -1.0, None]})
            .select(result = expr.stats.gamma.std(2.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.gamma.std(2.5), None, None]
 
#-----------------------------------------------------------------------------#
# ---- GAMMA.INTERVAL(confidence, a, loc, scale)
#-----------------------------------------------------------------------------#
class TestGammaInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.99, 0.50, 0.80, 0.95, 0.95, 0.75, 0.95, 0.99, 0.0])
        a_s    = np.array([5.0,  2.5,  1.5,  10.0,  1.25, 0.5,  0.25, 15.0, 7.5,  2.0,  2.5])
        locs   = np.array([ 0.0,  5.0, -3.0,  0.0,  1.0,  0.0,  0.0, -5.0, 10.0, 50.0, 2.0])
        scales = np.array([ 1.0,  2.0,  1.0,  1.0,  0.5,  1.0,  1.0,  2.0,  3.0, 10.0, 3.0])
        outs = np.array([rl.gamma.interval(conf, a, loc, scale) for (conf, a, loc, scale) in zip(confs, a_s, locs, scales)])
        refs = np.array([sc.gamma.interval(conf, a, loc, scale) for (conf, a, loc, scale) in zip(confs, a_s, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # confidence = 1 spans the whole support: [loc, +inf)
        assert rl.gamma.interval(1.0, 2.5, 0.0, 1.0) == sc.gamma.interval(1.0, 2.5, 0.0, 1.0)
 
    def test_02(self):
        rng    = np.random.RandomState(909)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        a_s    = rng.uniform(0.00001, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.gamma.interval(conf, a, loc, scale) for (conf, a, loc, scale) in zip(confs, a_s, locs, scales)])
        refs = np.array([sc.gamma.interval(conf, a, loc, scale) for (conf, a, loc, scale) in zip(confs, a_s, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95, 0.5, 0.5, 0.5, 0.5])
        a_s    = np.array([  2.5,        2.5,      5.0,      5.0,  2.5,   2.5,  2.5, 5e2, 5e5, 5e-4, 5e-7])
        locs   = np.array([  0.0,        0.0,      0.0,      0.0,  1e6,  -1e6,  0.0, 10, 10, 10, 10])
        scales = np.array([  1.0,        1.0,      1.0,      1.0, 1e-6,   1e6,  1e6, 2, 2, 2, 2])
        outs = np.array([rl.gamma.interval(conf, a, loc, scale) for (conf, a, loc, scale) in zip(confs, a_s, locs, scales)])
        qs   = (1.0 - confs) / 2.0
        refs = np.array([(sc.gamma.ppf(q, a, loc, scale), sc.gamma.isf(q, a, loc, scale))
                        for (q, a, loc, scale) in zip(qs, a_s, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Bounds are the symmetric-probability quantiles: [ppf((1-c)/2), isf((1-c)/2)]
        assert rl.gamma.interval(0.90, 3.5, 1.0, 2.0) == pytest.approx(
            (rl.gamma.ppf(0.05, 3.5, 1.0, 2.0), rl.gamma.isf(0.05, 3.5, 1.0, 2.0)),
            abs=abs_thresh, rel=rel_thresh,
        )
        # A gamma with a = 1 is an exponential, and with (df/2, 2) a chi-squared
        assert rl.gamma.interval(0.95, 1.0, 0.0, 3.0) == pytest.approx(
            rl.expon.interval(0.95, 0.0, 3.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.gamma.interval(0.95, 2.0, 0.0, 2.0) == pytest.approx(
            rl.chi2.interval(0.95, 4.0), abs=abs_thresh, rel=rel_thresh)
        # confidence = 0 collapses both bounds onto the median
        assert rl.gamma.interval(0.0, 2.5, 3.0, 2.0) == pytest.approx(sc.gamma.interval(0.0, 2.5, 3.0, 2.0), abs=abs_thresh, rel=rel_thresh)
        # confidence = 1 spans the whole support: [loc, +inf)
        assert rl.gamma.interval(1.0, 1.0, 7.0, 1.0) == sc.gamma.interval(1.0, 1.0, 7.0, 1.0)
        # Degenerate scale = +inf pushes both quantiles to +inf
        assert rl.gamma.interval(0.95, 2.0, 0.0, float('inf')) == (float('inf'), float('inf'))
 
    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.interval(conf, 2.5, 0.0, 1.0)
 
    def test_05(self):
        for a in [0.0, -1.0, -5.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.interval(0.95, a, 0.0, 1.0)
 
    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.interval(0.95, 2.5, loc, 1.0)
 
    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.gamma.interval(0.95, 2.5, 0.0, scale)

    def test_08(self):
        # All-scalar still returns a plain tuple of two floats
        lo, hi = rl.gamma.interval(0.95, 2.0)
        assert isinstance(lo, float) and isinstance(hi, float)

        # A Series argument turns it into a tuple of two Series
        lower, upper = rl.gamma.interval(0.95, pl.Series([2.5, 10.0]))
        assert isinstance(lower, pl.Series) and isinstance(upper, pl.Series)
        assert lower.dtype == pl.Float64 and upper.dtype == pl.Float64
        assert (lower[0], upper[0]) == rl.gamma.interval(0.95, 2.5)
        assert (lower[1], upper[1]) == rl.gamma.interval(0.95, 10.0)

        # Both halves carry the broadcast name
        lower, upper = rl.gamma.interval(0.95, pl.Series("a", [2.5, 10.0]))
        assert lower.name == "a" and upper.name == "a"

        # A length-1 Series broadcasts like a scalar
        lower, upper = rl.gamma.interval(pl.Series([0.90, 0.95]), pl.Series([2.5]))
        assert (lower[1], upper[1]) == rl.gamma.interval(0.95, 2.5)

        # `loc` shifts both halves, `scale` stretches them
        lower, upper = rl.gamma.interval(0.95, 2.5, pl.Series([0.0, 100.0]))
        assert (lower[1], upper[1]) == rl.gamma.interval(0.95, 2.5, 100.0)
        lower, upper = rl.gamma.interval(0.95, 2.5, 0.0, pl.Series([1.0, 2.0]))
        assert (lower[1], upper[1]) == rl.gamma.interval(0.95, 2.5, 0.0, 2.0)

        # The bounds are the symmetric-probability quantiles, row by row
        confs = pl.Series([0.50, 0.90, 0.99])
        lower, upper = rl.gamma.interval(confs, 3.5, 1.0, 2.0)
        qs = (1.0 - confs) / 2.0
        assert lower.to_list() == rl.gamma.ppf(qs, 3.5, 1.0, 2.0).to_list()
        assert upper.to_list() == rl.gamma.isf(qs, 3.5, 1.0, 2.0).to_list()

        # confidence == 1.0 is the degenerate case: [loc, +inf), which is why both
        # halves are Float64
        lower, upper = rl.gamma.interval(pl.Series([0.95, 1.0]), 2.5, 3.0)
        assert lower.to_list()[1] == 3.0
        assert np.isinf(upper.to_list()[1])

        # A null or a domain violation nulls both halves of that row
        for lower, upper in [
            rl.gamma.interval(pl.Series([0.95, None]), 2.5),
            rl.gamma.interval(pl.Series([0.95, 1.5]), 2.5),                # confidence outside [0; 1]
            rl.gamma.interval(pl.Series([0.95, -0.5]), 2.5),               # confidence outside [0; 1]
            rl.gamma.interval(pl.Series([0.95, float("nan")]), 2.5),       # confidence not a number
            rl.gamma.interval(0.95, pl.Series([2.5, None])),
            rl.gamma.interval(0.95, pl.Series([2.5, 0.0])),                # a <= 0
            rl.gamma.interval(0.95, pl.Series([2.5, float("inf")])),       # a not finite
            rl.gamma.interval(0.95, 2.5, pl.Series([0.0, float("inf")])),  # loc not finite
            rl.gamma.interval(0.95, 2.5, 0.0, pl.Series([1.0, 0.0])),      # scale <= 0
        ]:
            assert lower.to_list()[1] is None and upper.to_list()[1] is None

        # The scalar path stays strict
        with pytest.raises(Exception):
            rl.gamma.interval(1.5, 2.5)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gamma.interval(0.95, pl.Series([2.5, 10.0, 1.0]), pl.Series([0.0, 1.0]))

    def test_09(self):
        data = {"a": [2.5, 10.0]}
        lo_want = [rl.gamma.interval(0.95, 2.5)[0], rl.gamma.interval(0.95, 10.0)[0]]
        hi_want = [rl.gamma.interval(0.95, 2.5)[1], rl.gamma.interval(0.95, 10.0)[1]]

        # The expression is one struct column with `lower` / `upper`
        out = (pl.LazyFrame(data)
            .select(ci = expr.stats.gamma.interval(0.95, "a"))
            .collect())
        assert out["ci"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        assert out["ci"].struct.field("lower").to_list() == lo_want
        assert out["ci"].struct.field("upper").to_list() == hi_want

        # `unnest` gives two plain columns on a DataFrame
        out = (pl.DataFrame(data)
            .with_columns(ci = expr.stats.gamma.interval(0.95, "a"))
            .unnest("ci"))
        assert out.columns == ["a", "lower", "upper"]
        assert out["lower"].to_list() == lo_want and out["upper"].to_list() == hi_want

        # Either bound can be taken on its own
        assert (pl.LazyFrame(data)
            .select(lo = expr.stats.gamma.interval(0.95, "a").struct.field("lower"))
            .collect())["lo"].to_list() == lo_want

        # The two halves must reproduce `interval`'s quantiles - `ppf((1-c)/2)` on the
        # low side and `isf((1-c)/2)` on the high side - across the whole range, not
        # just the two rows above
        confs = [i / 20 for i in range(1, 20)]
        out = (pl.LazyFrame({"c": confs})
            .select(ci = expr.stats.gamma.interval("c", 3.65, 1.0, 2.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.gamma.interval(c, 3.65, 1.0, 2.0)[0] for c in confs]
        assert out["ci"].struct.field("upper").to_list() == [rl.gamma.interval(c, 3.65, 1.0, 2.0)[1] for c in confs]

        # confidence == 1.0 gives (loc, +inf), the case a bounded output dtype would
        # break on; confidence == 0.0 collapses both halves onto the median
        out = (pl.LazyFrame({"c": [1.0, 0.0]})
            .select(ci = expr.stats.gamma.interval("c", 2.5, 4.0))
            .collect())
        assert out["ci"].struct.field("lower").to_list()[0] == 4.0
        assert np.isinf(out["ci"].struct.field("upper").to_list()[0])
        assert out["ci"].struct.field("lower").to_list()[1] == rl.gamma.median(2.5, 4.0)
        assert out["ci"].struct.field("upper").to_list()[1] == pytest.approx(
            rl.gamma.median(2.5, 4.0), abs=abs_thresh, rel=rel_thresh
        )

        # Both halves of a bad row are null, and the query does not abort. The
        # `confidence` guard lives in the plugin, not in `ppf` / `isf`, because
        # (1 - confidence) / 2 stays inside [0; 1] for confidence down to -1.
        out = (pl.LazyFrame({"c": [0.95, 1.5, -0.5, float("nan"), None]})
            .select(ci = expr.stats.gamma.interval("c", 2.5))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [
            rl.gamma.interval(0.95, 2.5)[0], None, None, None, None
        ]
        assert out["ci"].struct.field("upper").to_list() == [
            rl.gamma.interval(0.95, 2.5)[1], None, None, None, None
        ]

        # ... and the same for a bad parameter
        out = (pl.LazyFrame({"a": [2.5, 0.0, None]})
            .select(ci = expr.stats.gamma.interval(0.95, "a"))
            .collect())
        assert out["ci"].struct.field("lower").to_list() == [rl.gamma.interval(0.95, 2.5)[0], None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"c": [i / 100 for i in range(1, 100)]}) \
            .select(ci = expr.stats.gamma.interval("c", 2.0))
        assert lf.collect(engine="streaming")["ci"].struct.field("lower").to_list() == \
               lf.collect(engine="in-memory")["ci"].struct.field("lower").to_list()
