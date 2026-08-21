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

#-----------------------------------------------------------------------------#
# ---- ORACLE
#-----------------------------------------------------------------------------#
GUARD_DPS = 50

def _min_dps(q):
    # Working precision must hold 1 - q exactly: q carries 53 significant bits at exponent
    # frexp(q)[1], so 1 - q needs 53 + max(0, -frexp(q)[1]) bits. Without this, a tiny q would
    # round 1 - q to 1 and the upper bound would silently lose the scale*q term.
    bits = 53 + max(0, -math.frexp(q)[1])
    return max(GUARD_DPS, int(bits * 0.30103) + 2)


def _endpoint(q, loc, scale, tail):
    # Exact loc + q*scale ("lower") or loc + (1 - q)*scale ("upper").
    #
    # q, loc and scale are f64 values and mp.mpf() converts them losslessly, so the only
    # approximation is the working precision. It is raised until at least GUARD_DPS
    # significant digits survive the loc + scale*w cancellation, which bites whenever the
    # support straddles zero.
    dps = _min_dps(q)
    for _ in range(8):
        with mp.workdps(dps):
            w = mp.mpf(q) if tail == "lower" else mp.mpf(1) - mp.mpf(q)
            a = mp.mpf(loc)
            b = mp.mpf(scale) * w
            val = a + b
            big = max(abs(a), abs(b))
            if val == 0 or big == 0:
                return +val
            lost = int(mp.log(big / abs(val), 10)) + 1
            if dps >= lost + GUARD_DPS:
                return +val
        dps = lost + GUARD_DPS
    raise RuntimeError("oracle did not converge for q=%r, loc=%r, scale=%r" % (q, loc, scale))


def oracle_ppf(q, loc = 0.0, scale = 1.0):
    # Mirrors uniform::ppf, including the order of its edge cases.
    if q == 0.0:
        return mp.mpf(loc)
    if q == 1.0:
        return mp.mpf(loc) + mp.mpf(scale)
    return _endpoint(q, loc, scale, "lower")

def oracle_isf(q, loc = 0.0, scale = 1.0):
    # Mirrors uniform::isf: q == 1 returns `loc`, q == 0 returns the upper endpoint.
    if q == 1.0:
        return mp.mpf(loc)
    if q == 0.0:
        return mp.mpf(loc) + mp.mpf(scale)
    return _endpoint(q, loc, scale, "upper")

# --------------------------------------------------------------------------- #
# ---- EXAMPLES
# --------------------------------------------------------------------------- #
class TestUniformExamples:
    def test_rvs(self):
        assert rl.uniform.rvs(0, 1, 5, 123).to_list() == [0.3894086463067822, 0.44891834729437935, 0.26909056452984315, 0.032355214530845534, 0.762437832486771]
        assert rl.uniform.rvs(2.5, random_state = 123).to_list() == [2.8894086463067823]
        assert rl.uniform.rvs(0, 2, random_state = 123).to_list() == [0.7788172926135644]

    def test_pdf(self):
        assert rl.uniform.pdf(0.5) == 1.0
        assert rl.uniform.pdf(2.0, 0.0, 3.0) == 0.3333333333333333
        assert rl.uniform.pdf(5.5, 2.5, 4.0) == 0.25

    def test_cdf(self):
        assert rl.uniform.cdf(0.5) == 0.5
        assert rl.uniform.cdf(2.0, 0.0, 3.0) == 0.6666666666666666
        assert rl.uniform.cdf(5.5, 2.5, 4.0) == 0.75

    def test_sf(self):
        assert rl.uniform.sf(0.5) == 0.5
        assert rl.uniform.sf(2.0, 0.0, 3.0) == 0.3333333333333333
        assert rl.uniform.sf(5.5, 2.5, 4.0) == 0.25

    def test_ppf(self):
        assert rl.uniform.ppf(0.5) == 0.5
        assert rl.uniform.ppf(0.6666666666666666, 0.0, 3.0) == 2.0
        assert rl.uniform.ppf(0.75, 2.5, 4.0) == 5.5

    def test_isf(self):
        assert rl.uniform.isf(0.5) == 0.5
        assert rl.uniform.isf(0.33333333333333337, 0.0, 3.0) == 2.0
        assert rl.uniform.isf(0.25, 2.5, 4.0) == 5.5

    def test_median(self):
        assert rl.uniform.median(0.0, 1.0) == 0.5
        assert rl.uniform.median(0.0, 3.0) == 1.5
        assert rl.uniform.median(2.5, 4.0) == 4.5

    def test_mean(self):
        assert rl.uniform.mean(0.0, 1.0) == 0.5
        assert rl.uniform.mean(0.0, 3.0) == 1.5
        assert rl.uniform.mean(2.5, 4.0) == 4.5

    def test_var(self):
        assert rl.uniform.var(0.0, 1.0) == 0.08333333333333333
        assert rl.uniform.var(0.0, 3.0) == 0.75
        assert rl.uniform.var(2.5, 4.0) == 1.3333333333333333

    def test_std(self):
        assert rl.uniform.std(0.0, 1.0) == 0.28867513459481287
        assert rl.uniform.std(0.0, 3.0) == 0.8660254037844386
        assert rl.uniform.std(2.5, 4.0) == 1.1547005383792515

    def test_interval(self):
        assert rl.uniform.interval(0.95, 0.0, 1.0) == (0.025000000000000022, 0.975)
        assert rl.uniform.interval(0.99, 0.0, 3.0) == (0.015000000000000013, 2.985)
        assert rl.uniform.interval(0.9, 2.5, 4.0) == (2.7, 6.3)

#-----------------------------------------------------------------------------#
# ---- POLARS EXPRESSION CONTRACT
#-----------------------------------------------------------------------------#
class TestUniformPolarsContract:
    def test_01(self):
        lf = pl.LazyFrame({"x": [0.25, 1.5, 4.0], "scale": [1.0, 3.0, 5.0]})
        out = lf.with_columns(
            pdf      = expr.stats.uniform.pdf("x", 0.0, "scale"),
            cdf      = expr.stats.uniform.cdf("x", 0.0, "scale"),
            sf       = expr.stats.uniform.sf("x", 0.0, "scale"),
            ppf      = expr.stats.uniform.ppf(pl.lit(0.5), 0.0, "scale"),
            isf      = expr.stats.uniform.isf(pl.lit(0.5), 0.0, "scale"),
            median   = expr.stats.uniform.median(0.0, "scale"),
            mean     = expr.stats.uniform.mean(0.0, "scale"),
            var      = expr.stats.uniform.var(0.0, "scale"),
            std      = expr.stats.uniform.std(0.0, "scale"),
            rvs      = expr.stats.uniform.rvs(0.0, "scale", random_state=1),
            interval = expr.stats.uniform.interval(pl.lit(0.95), 0.0, "scale"),
        ).collect()
        assert out.height == 3
        assert out["interval"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        for name in ["pdf", "cdf", "sf", "ppf", "isf", "median", "mean", "var", "std", "rvs"]:
            assert out[name].dtype == pl.Float64

#-----------------------------------------------------------------------------#
# ---- UNIFORM.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestUniformRVS:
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
            out = rl.uniform.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)
                assert np.all(out <= loc + scale)

        # `rng.f64_inclusive()` is drawn from [0; 1], so the upper endpoint is reachable in exact
        # arithmetic.
        out = rl.uniform.rvs(0.0, 1.0, 100000, 5).to_numpy()
        assert np.all((out >= 0.0) & (out <= 1.0))

    def test_02(self):
        rng    = np.random.RandomState(11)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000

        for loc, scale, seed in zip(locs, scales, seeds):
            out1 = rl.uniform.rvs(loc, scale, 50, int(seed)).to_numpy()
            out2 = rl.uniform.rvs(loc, scale, 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)

        for loc, scale, seed in zip(locs, scales, seeds):
            samples = np.array(rl.uniform.rvs(loc, scale, n, int(seed)))
            var     = scale ** 2 / 12.0
            mu4     = scale ** 4 / 80.0
            se_mean = math.sqrt(var / n)
            se_var  = math.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + scale / 2.0)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var

    def test_03(self):
        # The draws must actually be uniform, not merely have the right first two moments
        for loc, scale, seed in [(0.0, 1.0, 7), (-10.0, 4.0, 8), (100.0, 0.5, 9)]:
            samples = rl.uniform.rvs(loc, scale, 20000, seed).to_numpy()
            assert sc.kstest(samples, sc.uniform(loc=loc, scale=scale).cdf).pvalue > 0.001

    def test_04(self):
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
            out = rl.uniform.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.rvs(loc, 1, 5)

    def test_06(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.rvs(0, scale, 5)

    def test_07(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.uniform.rvs(0, 1, size)

    def test_08(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.uniform.rvs(0, 1, 5, random_state)

    def test_09(self):
        # The eager form takes scalars only, because `size` already fixes the length
        with pytest.raises(Exception):
            rl.uniform.rvs(pl.Series([0.0, 1.0]))
        with pytest.raises(Exception):
            rl.uniform.rvs(0.0, pl.Series([1.0, 2.0]))

        # The expression draws once per row, so the frame supplies the size
        out = (pl.LazyFrame({"loc": [0.0] * 7})
            .select(d = expr.stats.uniform.rvs("loc", 1.0, random_state=123))
            .collect())
        assert out.height == 7
        assert out["d"].dtype == pl.Float64
        assert all(0.0 <= v <= 1.0 for v in out["d"].to_list())

    def test_10(self):
        # The expression is keyed by row index, so slicing and the streaming engine agree
        lf = pl.LazyFrame({"loc": [float(i) for i in range(500)]}) \
            .select(d = expr.stats.uniform.rvs("loc", 1.0, random_state=404))
        assert lf.collect(engine="streaming")["d"].to_list() == \
               lf.collect(engine="in-memory")["d"].to_list()

        # A global row index makes `.over()` independent per group
        df = pl.DataFrame({"site": ["A"] * 4 + ["B"] * 4, "loc": [2.0] * 8})
        naive = df.with_columns(
            d = expr.stats.uniform.rvs("loc", random_state=404).over("site"))["d"].to_list()
        assert naive[:4] == naive[4:]           # every group restarts the index at 0
        fixed = df.with_row_index("row").with_columns(
            d = expr.stats.uniform.rvs("loc", random_state=404, index="row").over("site")
        )["d"].to_list()
        assert fixed[:4] != fixed[4:]

#-----------------------------------------------------------------------------#
# ---- UNIFORM.PDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformPDF:
    def test_01(self):
        xs     = np.array([0.0, 0.5, 1.0, 2.0, 5.5, -1.0, 7.5, 5.0, 2.5, 6.5, 0.0,   0.0,  0.0,  100.0, 1e-300])
        locs   = np.array([0.0, 0.0, 0.0, 0.0, 2.5,  0.0, 2.5, 5.0, 2.5, 2.5, 0.0,   0.0,  0.0,    0.0, 0.0])
        scales = np.array([1.0, 1.0, 1.0, 3.0, 4.0,  1.0, 4.0, 1.0, 4.0, 4.0, 100.0, 0.01, 1e6,    1.0, 1e-300])
        outs = np.array([rl.uniform.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.uniform.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Both endpoints belong to the support, one ulp beyond either does not
        assert rl.uniform.pdf(math.nextafter(2.5, -math.inf), 2.5, 4.0) == 0.0
        assert rl.uniform.pdf(math.nextafter(6.5,  math.inf), 2.5, 4.0) == 0.0

    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.uniform.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.uniform.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        rng    = np.random.RandomState(2024)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        xs     = locs + rng.uniform(0.0, 1.0, 1000) * scales
        outs = np.array([rl.uniform.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        assert np.all(outs == pytest.approx(1.0 / scales, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs > 0.0)

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.uniform.pdf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.pdf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.pdf(0.0, 0.0, scale)

    def test_07(self):
        # Multiple Polars Series
        assert rl.uniform.pdf(pl.Series([0.25, 0.75])).to_list() == [
            rl.uniform.pdf(0.25), rl.uniform.pdf(0.75)
        ]
        assert rl.uniform.pdf(2.0, pl.Series([0.0, 1.0])).to_list() == [
            rl.uniform.pdf(2.0, 0.0), rl.uniform.pdf(2.0, 1.0)
        ]
        assert rl.uniform.pdf(pl.Series([0.5, 5.5]), pl.Series([0.0, 2.5]),
                              pl.Series([1.0, 4.0])).to_list() == [
            rl.uniform.pdf(0.5, 0.0, 1.0), rl.uniform.pdf(5.5, 2.5, 4.0)
        ]

        # A length-1 Series broadcasts like a scalar
        assert rl.uniform.pdf(pl.Series([0.25, 0.75]), pl.Series([0.0])).to_list() == [
            rl.uniform.pdf(0.25), rl.uniform.pdf(0.75)
        ]

        # The result is Float64 and named after the first Series argument
        assert rl.uniform.pdf(pl.Series("x", [0.25, 0.75])).name == "x"
        assert rl.uniform.pdf(2.0, pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.uniform.pdf(0.5, 0.0, pl.Series("scale", [1.0, 2.0])).name == "scale"
        assert rl.uniform.pdf(pl.Series([0.25, 0.75])).dtype == pl.Float64

        # An integer column is cast to Float64, it is not rejected
        assert rl.uniform.pdf(pl.Series([0, 1])).to_list() == [
            rl.uniform.pdf(0.0), rl.uniform.pdf(1.0)
        ]

        # A DataFrame column is just a Series
        frame = pl.DataFrame({"x": [0.5, 5.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]})
        assert rl.uniform.pdf(frame["x"], frame["loc"], frame["scale"]).to_list() == [
            rl.uniform.pdf(0.5, 0.0, 1.0), rl.uniform.pdf(5.5, 2.5, 4.0)
        ]

        # Input Violations
        assert rl.uniform.pdf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.uniform.pdf(0.5, pl.Series([0.0, None])).to_list()[1] is None
        assert rl.uniform.pdf(0.5, 0.0, pl.Series([1.0, None])).to_list()[1] is None
        assert all(x is None for x in rl.uniform.pdf(pl.Series([None, None])).to_list())
        assert rl.uniform.pdf(pl.Series([0.5, float("inf")])).to_list()[1] is None       # x not finite
        assert rl.uniform.pdf(pl.Series([0.5, float("-inf")])).to_list()[1] is None      # x not finite
        assert rl.uniform.pdf(pl.Series([0.5, float("nan")])).to_list()[1] is None       # x not finite
        assert rl.uniform.pdf(0.5, pl.Series([0.0, float("inf")])).to_list()[1] is None  # loc not finite
        assert rl.uniform.pdf(0.5, pl.Series([0.0, float("nan")])).to_list()[1] is None  # loc not finite
        assert rl.uniform.pdf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None      # scale <= 0
        assert rl.uniform.pdf(0.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None     # scale <= 0
        assert rl.uniform.pdf(0.5, 0.0, pl.Series([1.0, float("nan")])).to_list()[1] is None

        # `scale = +inf` is a value, not a violation: the density flattens onto 0
        assert rl.uniform.pdf(0.5, 0.0, pl.Series([float("inf")])).to_list() == [0.0]

        # Outside the support is a value, not a violation
        assert rl.uniform.pdf(pl.Series([-1.0, 0.5])).to_list()[0] == 0.0
        assert rl.uniform.pdf(pl.Series([2.0, 0.5])).to_list()[0] == 0.0

        # The scalar path stays strict where the Series path nulls
        with pytest.raises(Exception):
            rl.uniform.pdf(0.5, 0.0, 0.0)

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.uniform.pdf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.5, 5.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.uniform.pdf(0.5, 0.0, 1.0), rl.uniform.pdf(5.5, 2.5, 4.0)]

        # Polars DataFrame
        out = pl.DataFrame(data).with_columns(
            result = expr.stats.uniform.pdf("x", "loc", "scale"))
        assert out.columns == ["x", "loc", "scale", "result"]
        assert out["result"].dtype == pl.Float64
        assert out["result"].to_list() == want

        # Polars LazyFrame
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.pdf(pl.col("x"), pl.col("loc"), pl.col("scale")))
            .collect())["result"].to_list() == want

        # Literals broadcast against columns
        assert (pl.LazyFrame({"x": [0.5, 2.0]})
            .select(result = expr.stats.uniform.pdf("x", 0.0, 3.0))
            .collect())["result"].to_list() == [
                rl.uniform.pdf(0.5, 0.0, 3.0), rl.uniform.pdf(2.0, 0.0, 3.0)]

        # `loc` and `scale` default to 0 and 1 and are broadcastable per row
        assert (pl.LazyFrame({"x": [0.5, 2.0], "loc": [0.0, 1.0]})
            .select(result = expr.stats.uniform.pdf("x", "loc"))
            .collect())["result"].to_list() == [
                rl.uniform.pdf(0.5), rl.uniform.pdf(2.0, 1.0)]

        # A bad row nulls that row rather than aborting the query
        assert (pl.LazyFrame({"x": [0.5, float("inf"), float("nan"), None]})
            .select(result = expr.stats.uniform.pdf("x"))
            .collect())["result"].to_list() == [rl.uniform.pdf(0.5), None, None, None]
        assert (pl.LazyFrame({"loc": [0.0, float("inf"), None]})
            .select(result = expr.stats.uniform.pdf(0.5, "loc"))
            .collect())["result"].to_list() == [rl.uniform.pdf(0.5), None, None]
        assert (pl.LazyFrame({"scale": [1.0, 0.0, -1.0, float("nan"), None]})
            .select(result = expr.stats.uniform.pdf(0.5, 0.0, "scale"))
            .collect())["result"].to_list() == [rl.uniform.pdf(0.5), None, None, None, None]

        # The streaming engine agrees with the in-memory one
        lf = pl.LazyFrame({"x": [i / 100 for i in range(200)]}) \
            .select(result = expr.stats.uniform.pdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- UNIFORM.CDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformCDF:
    def test_01(self):
        xs     = np.array([0.0, 0.5, 1.0, 2.0, 5.5, -1.0, 7.5, 2.5, 6.5, 0.0,   50.0, 1e5])
        locs   = np.array([0.0, 0.0, 0.0, 0.0, 2.5,  0.0, 2.5, 2.5, 2.5, 0.0,    0.0, 0.0])
        scales = np.array([1.0, 1.0, 1.0, 3.0, 4.0,  1.0, 4.0, 4.0, 4.0, 100.0, 1e6, 1e-6])
        outs = np.array([rl.uniform.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.uniform.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(43)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.uniform.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.uniform.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all((outs >= 0.0) & (outs <= 1.0))

    def test_03(self):
        for loc, scale in [(0.0, 1.0), (-5.0, 2.0), (1e6, 1e3)]:
            grid = np.linspace(loc - scale, loc + 2 * scale, 1000)
            vals = np.array([rl.uniform.cdf(float(x), loc, scale) for x in grid])
            assert np.all(np.diff(vals) >= 0.0)
            assert vals[0] == 0.0 and vals[-1] == 1.0

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.uniform.cdf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.cdf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.cdf(0.0, 0.0, scale)

    def test_07(self):
        assert rl.uniform.cdf(pl.Series([0.25, 0.75])).to_list() == [
            rl.uniform.cdf(0.25), rl.uniform.cdf(0.75)
        ]
        assert rl.uniform.cdf(pl.Series("x", [0.25, 0.75])).name == "x"
        assert rl.uniform.cdf(pl.Series([0.25, 0.75])).dtype == pl.Float64
        assert rl.uniform.cdf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.uniform.cdf(pl.Series([0.5, float("inf")])).to_list()[1] is None
        assert rl.uniform.cdf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None
        # `scale = +inf` flattens the CDF onto 0 for every finite x
        assert rl.uniform.cdf(0.5, 0.0, pl.Series([float("inf")])).to_list() == [0.0]
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.uniform.cdf(pl.Series([0.25, 0.5, 0.75]), pl.Series([0.0, 1.0]))

    def test_08(self):
        data = {"x": [0.5, 5.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.uniform.cdf(0.5, 0.0, 1.0), rl.uniform.cdf(5.5, 2.5, 4.0)]
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.cdf("x", "loc", "scale"))
            .collect())["result"].to_list() == want
        lf = pl.LazyFrame({"x": [i / 100 for i in range(200)]}) \
            .select(result = expr.stats.uniform.cdf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- UNIFORM.SF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformSF:
    def test_01(self):
        xs     = np.array([0.0, 0.5, 1.0, 2.0, 5.5, -1.0, 7.5, 2.5, 6.5, 0.0,   50.0, 1e5])
        locs   = np.array([0.0, 0.0, 0.0, 0.0, 2.5,  0.0, 2.5, 2.5, 2.5, 0.0,    0.0, 0.0])
        scales = np.array([1.0, 1.0, 1.0, 3.0, 4.0,  1.0, 4.0, 4.0, 4.0, 100.0, 1e6, 1e-6])
        outs = np.array([rl.uniform.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = np.array([sc.uniform.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(44)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.uniform.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = np.array([sc.uniform.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all((outs >= 0.0) & (outs <= 1.0))

    def test_03(self):
        rng    = np.random.RandomState(45)
        locs   = rng.uniform(-1e8, 1e8, 1000)
        scales = rng.uniform(1e-4, 1e3, 1000)
        fracs  = 10.0 ** rng.uniform(-14.0, -1.0, 1000)
        xs     = [float(l + s * (1.0 - f)) for l, s, f in zip(locs, scales, fracs)]
        outs = np.array([rl.uniform.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = np.array([sc.uniform.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=1e-9))

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.uniform.sf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.sf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.sf(0.0, 0.0, scale)

    def test_07(self):
        assert rl.uniform.sf(pl.Series([0.25, 0.75])).to_list() == [
            rl.uniform.sf(0.25), rl.uniform.sf(0.75)
        ]
        assert rl.uniform.sf(pl.Series("x", [0.25, 0.75])).name == "x"
        assert rl.uniform.sf(pl.Series([0.25, 0.75])).dtype == pl.Float64
        assert rl.uniform.sf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.uniform.sf(pl.Series([0.5, float("nan")])).to_list()[1] is None
        assert rl.uniform.sf(0.5, 0.0, pl.Series([1.0, -1.0])).to_list()[1] is None
        # An unbounded support leaves every finite x at the very bottom of it
        assert rl.uniform.sf(0.5, 0.0, pl.Series([float("inf")])).to_list() == [1.0]
        # CDF and SF partition the probability on the support
        for x in [0.0, 0.25, 0.5, 0.75, 1.0]:
            assert rl.uniform.cdf(x) + rl.uniform.sf(x) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        data = {"x": [0.5, 5.5], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.uniform.sf(0.5, 0.0, 1.0), rl.uniform.sf(5.5, 2.5, 4.0)]
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.sf("x", "loc", "scale"))
            .collect())["result"].to_list() == want
        lf = pl.LazyFrame({"x": [i / 100 for i in range(200)]}) \
            .select(result = expr.stats.uniform.sf("x", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- UNIFORM.PPF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformPPF:
    def test_01(self):
        qs     = np.array([0.0, 0.5, 1.0, 0.25, 0.75, 0.6666666666666666, 0.05, 0.95, 1e-12, 1.0 - 1e-12, 0.0, 1.0])
        locs   = np.array([0.0, 0.0, 0.0,  0.0,  2.5,                0.0,  2.5,  2.5,   0.0,         0.0, 2.5, 2.5])
        scales = np.array([1.0, 1.0, 1.0,  1.0,  4.0,                3.0,  4.0,  4.0,   1.0,         1.0, 4.0, 4.0])
        outs = np.array([rl.uniform.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = np.array([sc.uniform.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(46)
        qs     = rng.uniform(0.0, 1.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.uniform.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = np.array([sc.uniform.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs >= locs)
        assert np.all(outs <= locs + scales)

    def test_03(self):
        rng    = np.random.RandomState(47)
        qs     = rng.uniform(1e-9, 1.0 - 1e-9, 500)
        scales = rng.uniform(1e-3, 1e6, 500)
        locs   = -qs * scales
        outs = [rl.uniform.ppf(float(q), float(l), float(s)) for q, l, s in zip(qs, locs, scales)]
        refs = [float(oracle_ppf(float(q), float(l), float(s))) for q, l, s in zip(qs, locs, scales)]
        assert outs == refs

    def test_04(self):
        # ppf and cdf invert each other on the support
        rng    = np.random.RandomState(48)
        qs     = rng.uniform(1e-6, 1.0 - 1e-6, 500)
        locs   = rng.uniform(-100.0, 100.0, 500)
        scales = rng.uniform(0.001, 100.0, 500)
        for q, loc, scale in zip(qs, locs, scales):
            assert rl.uniform.cdf(rl.uniform.ppf(q, loc, scale), loc, scale) == \
                   pytest.approx(q, abs=abs_thresh, rel=1e-9)

    def test_05(self):
        for q in [-0.1, 1.1, float('inf'), float('-inf'), float('nan'), "abc", None, [0.5]]:
            with pytest.raises(Exception):
                rl.uniform.ppf(q, 0.0, 1.0)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.ppf(0.5, loc, 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.ppf(0.5, 0.0, scale)

    def test_08(self):
        assert rl.uniform.ppf(pl.Series([0.25, 0.75])).to_list() == [
            rl.uniform.ppf(0.25), rl.uniform.ppf(0.75)
        ]
        assert rl.uniform.ppf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.uniform.ppf(pl.Series([0.25, 0.75])).dtype == pl.Float64
        assert rl.uniform.ppf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.uniform.ppf(pl.Series([0.5, 1.5])).to_list()[1] is None    # q outside [0; 1]
        assert rl.uniform.ppf(pl.Series([0.5, -0.5])).to_list()[1] is None   # q outside [0; 1]
        assert rl.uniform.ppf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None
        # An unbounded support pushes every interior quantile to infinity
        assert rl.uniform.ppf(0.5, 0.0, pl.Series([float("inf")])).to_list() == [float("inf")]

    def test_09(self):
        data = {"q": [0.25, 0.75], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.uniform.ppf(0.25, 0.0, 1.0), rl.uniform.ppf(0.75, 2.5, 4.0)]
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.ppf("q", "loc", "scale"))
            .collect())["result"].to_list() == want
        lf = pl.LazyFrame({"q": [i / 200 for i in range(200)]}) \
            .select(result = expr.stats.uniform.ppf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- UNIFORM.ISF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformISF:
    def test_01(self):
        qs     = np.array([0.0, 0.5, 1.0, 0.25, 0.75, 0.33333333333333337, 0.05, 0.95, 1e-12, 1.0 - 1e-12, 0.0, 1.0])
        locs   = np.array([0.0, 0.0, 0.0,  0.0,  2.5,                 0.0,  2.5,  2.5,  0.0,          0.0, 2.5, 2.5])
        scales = np.array([1.0, 1.0, 1.0,  1.0,  4.0,                 3.0,  4.0,  4.0,  1.0,          1.0, 4.0, 4.0])
        outs = np.array([rl.uniform.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = np.array([sc.uniform.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(49)
        qs     = rng.uniform(0.0, 1.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.uniform.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = np.array([sc.uniform.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs >= locs)
        assert np.all(outs <= locs + scales)

    def test_03(self):
        for q in [1e-3, 1e-8, 1e-9, 1e-11, 1e-13, 1e-15, 1e-17, 1e-100, 1e-300]:
            assert rl.uniform.isf(q, -1.0, 1.0) == pytest.approx(
                float(oracle_isf(q, -1.0, 1.0)), abs=0.0, rel=rel_thresh)
        assert rl.uniform.isf(1e-300, -1.0, 1.0) == -1e-300

    def test_04(self):
        # isf(q) == ppf(1 - q) wherever `1 - q` is itself exact
        rng    = np.random.RandomState(50)
        qs     = rng.uniform(0.01, 0.99, 500)
        locs   = rng.uniform(-100.0, 100.0, 500)
        scales = rng.uniform(0.001, 100.0, 500)
        for q, loc, scale in zip(qs, locs, scales):
            assert rl.uniform.isf(q, loc, scale) == pytest.approx(
                rl.uniform.ppf(1.0 - q, loc, scale), abs=abs_thresh, rel=1e-9)

    def test_05(self):
        for q in [-0.1, 1.1, float('inf'), float('-inf'), float('nan'), "abc", None, [0.5]]:
            with pytest.raises(Exception):
                rl.uniform.isf(q, 0.0, 1.0)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.isf(0.5, loc, 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.isf(0.5, 0.0, scale)

    def test_08(self):
        assert rl.uniform.isf(pl.Series([0.25, 0.75])).to_list() == [
            rl.uniform.isf(0.25), rl.uniform.isf(0.75)
        ]
        assert rl.uniform.isf(pl.Series("q", [0.25, 0.75])).name == "q"
        assert rl.uniform.isf(pl.Series([0.25, 0.75])).dtype == pl.Float64
        assert rl.uniform.isf(pl.Series([0.5, None])).to_list()[1] is None
        assert rl.uniform.isf(pl.Series([0.5, 1.5])).to_list()[1] is None
        assert rl.uniform.isf(0.5, 0.0, pl.Series([1.0, 0.0])).to_list()[1] is None
        assert rl.uniform.isf(0.5, 0.0, pl.Series([float("inf")])).to_list() == [float("inf")]

    def test_09(self):
        data = {"q": [0.25, 0.75], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        want = [rl.uniform.isf(0.25, 0.0, 1.0), rl.uniform.isf(0.75, 2.5, 4.0)]
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.isf("q", "loc", "scale"))
            .collect())["result"].to_list() == want
        lf = pl.LazyFrame({"q": [i / 200 for i in range(200)]}) \
            .select(result = expr.stats.uniform.isf("q", 0.0, 2.0))
        assert lf.collect(engine="streaming")["result"].to_list() == \
               lf.collect(engine="in-memory")["result"].to_list()

#-----------------------------------------------------------------------------#
# ---- UNIFORM.MEDIAN(loc, scale) / UNIFORM.MEAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformMedianMean:
    def test_01(self):
        locs   = np.array([0.0, 0.0, 2.5, -3.0, 100.0, 0.0,  1e6, -1e6])
        scales = np.array([1.0, 3.0, 4.0,  1.0,   1.0, 1e-6, 1e3,  1e3])
        for f, ref in [(rl.uniform.median, sc.uniform.median), (rl.uniform.mean, sc.uniform.mean)]:
            outs = np.array([f(loc, scale) for (loc, scale) in zip(locs, scales)])
            refs = ref(locs, scales)
            assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(51)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        med  = np.array([rl.uniform.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        mean = np.array([rl.uniform.mean(loc, scale)   for (loc, scale) in zip(locs, scales)])
        assert np.all(med == pytest.approx(sc.uniform.median(locs, scales), abs=abs_thresh, rel=rel_thresh))
        assert np.all(mean == pytest.approx(sc.uniform.mean(locs, scales), abs=abs_thresh, rel=rel_thresh))
        # The distribution is symmetric, so the two coincide exactly
        assert np.array_equal(med, mean)

    def test_03(self):
        # The centre is the 0.5 quantile
        rng    = np.random.RandomState(52)
        for loc, scale in zip(rng.uniform(-100, 100, 200), rng.uniform(0.01, 100, 200)):
            assert rl.uniform.median(loc, scale) == pytest.approx(
                rl.uniform.ppf(0.5, loc, scale), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.median(loc, 1.0)
            with pytest.raises(Exception):
                rl.uniform.mean(loc, 1.0)

    def test_05(self):
        for scale in [0.0, -1.0, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.median(0.0, scale)
            with pytest.raises(Exception):
                rl.uniform.mean(0.0, scale)

    def test_06(self):
        assert rl.uniform.mean(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.uniform.mean(0.0, 1.0), rl.uniform.mean(2.5, 4.0)
        ]
        assert rl.uniform.mean(pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.uniform.mean(pl.Series([0.0, None])).to_list()[1] is None
        assert rl.uniform.median(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None

    def test_07(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.mean("loc", "scale"))
            .collect())["result"].to_list() == [rl.uniform.mean(0.0, 1.0), rl.uniform.mean(2.5, 4.0)]
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.median("loc", "scale"))
            .collect())["result"].to_list() == [rl.uniform.median(0.0, 1.0), rl.uniform.median(2.5, 4.0)]

#-----------------------------------------------------------------------------#
# ---- UNIFORM.VAR(loc, scale) / UNIFORM.STD(loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformVarStd:
    def test_01(self):
        locs   = np.array([0.0, 0.0, 2.5, -3.0, 100.0, 0.0,  1e6, -1e6])
        scales = np.array([1.0, 3.0, 4.0,  1.0,   1.0, 1e-6, 1e3,  1e3])
        outs_v = np.array([rl.uniform.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        outs_s = np.array([rl.uniform.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        assert np.all(outs_v == pytest.approx(sc.uniform.var(locs, scales), abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs_s == pytest.approx(sc.uniform.std(locs, scales), abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(53)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs_v = np.array([rl.uniform.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        outs_s = np.array([rl.uniform.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        assert np.all(outs_v == pytest.approx(sc.uniform.var(locs, scales), abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs_s == pytest.approx(sc.uniform.std(locs, scales), abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs_s ** 2 == pytest.approx(outs_v, abs=abs_thresh, rel=1e-9))

    def test_03(self):
        # `loc` only shifts the support, so neither moment may move with it
        for loc in [-1e6, -1.0, 0.0, 1.0, 1e6]:
            assert rl.uniform.var(loc, 4.0) == rl.uniform.var(0.0, 4.0)
            assert rl.uniform.std(loc, 4.0) == rl.uniform.std(0.0, 4.0)

    def test_04(self):
        # Squaring the scale would overflow past ~1.3e154; the standard deviation must not
        assert math.isfinite(rl.uniform.std(0.0, 1e300))
        assert rl.uniform.std(0.0, 1e300) == pytest.approx(1e300 / math.sqrt(12.0), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        # `loc` is unused, so it is not validated - matching every other distribution here
        assert rl.uniform.var(float('inf'), 1.0) == rl.uniform.var(0.0, 1.0)
        assert rl.uniform.std(float('nan'), 1.0) == rl.uniform.std(0.0, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.var(0.0, scale)
            with pytest.raises(Exception):
                rl.uniform.std(0.0, scale)

    def test_07(self):
        assert rl.uniform.var(pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0])).to_list() == [
            rl.uniform.var(0.0, 1.0), rl.uniform.var(2.5, 4.0)
        ]
        assert rl.uniform.std(pl.Series("loc", [0.0, 1.0])).name == "loc"
        assert rl.uniform.var(0.0, pl.Series([1.0, 0.0])).to_list()[1] is None

    def test_08(self):
        data = {"loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.var("loc", "scale"))
            .collect())["result"].to_list() == [rl.uniform.var(0.0, 1.0), rl.uniform.var(2.5, 4.0)]
        assert (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.std("loc", "scale"))
            .collect())["result"].to_list() == [rl.uniform.std(0.0, 1.0), rl.uniform.std(2.5, 4.0)]

#-----------------------------------------------------------------------------#
# ---- UNIFORM.INTERVAL(confidence, loc, scale)
#-----------------------------------------------------------------------------#
class TestUniformInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.80, 0.99, 0.50, 0.95, 0.95,  0.80, 0.95, 0.95,  0.95, 0.95, 0.75, 0.99, 0.0, 1.0, 1.0, 0.0])
        locs   = np.array([ 0.0,  0.0,  0.0,  0.0,  0.0,  5.0, -3.0, 100.0,  0.0,  0.0,   0.0, 10.0, -5.0, 50.0, 0.0, 0.0, 2.5, 2.5])
        scales = np.array([ 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   1.0,  2.5,  0.1, 100.0,  3.0,  2.0, 10.0, 1.0, 1.0, 4.0, 4.0])
        outs = np.array([rl.uniform.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.uniform.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(909)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.uniform.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.uniform.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs[:, 0] >= locs)
        assert np.all(outs[:, 1] <= locs + scales)
        assert np.all(outs[:, 1] >= outs[:, 0])

    def test_03(self):
        rng = np.random.RandomState(910)
        for conf, loc, scale in zip(rng.uniform(0.01, 0.99, 300),
                                    rng.uniform(-100.0, 100.0, 300),
                                    rng.uniform(0.01, 100.0, 300)):
            low, high = rl.uniform.interval(conf, loc, scale)
            centre = rl.uniform.median(loc, scale)
            assert (high - centre) == pytest.approx(centre - low, abs=abs_thresh, rel=1e-9)
            assert (rl.uniform.cdf(high, loc, scale) - rl.uniform.cdf(low, loc, scale)) == \
                   pytest.approx(conf, abs=abs_thresh, rel=1e-9)

    def test_04(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95])
        locs   = np.array([  0.0,       0.0,      0.0,      0.0,  1e6, -1e6,  0.0])
        scales = np.array([  1.0,       1.0,      1.0,      1.0,  1e3,  1e3, 1e-6])
        outs = np.array([rl.uniform.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.uniform.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_05(self):
        for confidence in [-0.1, 1.1, float('inf'), float('nan'), "abc", None]:
            with pytest.raises(Exception):
                rl.uniform.interval(confidence, 0.0, 1.0)

    def test_06(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.interval(0.95, loc, 1.0)

    def test_07(self):
        for scale in [0.0, -1.0, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.uniform.interval(0.95, 0.0, scale)

    def test_08(self):
        out = rl.uniform.interval(0.95, pl.Series([0.0, 2.5]), pl.Series([1.0, 4.0]))
        assert [tuple(v) for v in zip(out[0].to_list(), out[1].to_list())] == [
            rl.uniform.interval(0.95, 0.0, 1.0), rl.uniform.interval(0.95, 2.5, 4.0)
        ]

    def test_09(self):
        data = {"conf": [0.95, 0.90], "loc": [0.0, 2.5], "scale": [1.0, 4.0]}
        out = (pl.LazyFrame(data)
            .select(result = expr.stats.uniform.interval("conf", "loc", "scale"))
            .collect())
        assert out["result"].dtype == pl.Struct({"lower": pl.Float64, "upper": pl.Float64})
        got = [(r["lower"], r["upper"]) for r in out["result"].to_list()]
        assert got == [rl.uniform.interval(0.95, 0.0, 1.0), rl.uniform.interval(0.90, 2.5, 4.0)]

        # A bad row nulls that row rather than aborting the query
        bad = (pl.LazyFrame({"conf": [0.95, 1.5, None]})
            .select(result = expr.stats.uniform.interval("conf"))
            .collect())["result"].to_list()
        assert bad[1]["lower"] is None and bad[2]["lower"] is None
