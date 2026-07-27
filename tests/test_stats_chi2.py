#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import math
import pytest
from rustylab import stats as rl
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