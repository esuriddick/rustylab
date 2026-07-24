#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import math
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
        assert rl.t.ppf(0.578264733517196, 20.3, -2.5, 7.5) == -1.000000000000018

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
        assert rl.t.interval(0.90, 3.0, 0.0, 2.0) == (-4.706726869603648, 4.706726869603646)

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
        xs     = np.array([1e10, -1e10, 100.0, -100.0, 0.0,   0.0,  0.0,   0.0, 1e6])
        dfs    = np.array([25.0,  25.0,  25.0,   25.0,  5.0,   5.0, 10.3, 85.7, 1e6])
        locs   = np.array([ 0.0,   0.0,   0.0,    0.0,  0.0,   0.0,  0.0,  0.0, 0.0])
        scales = np.array([ 1.0,   1.0,   1.0,    1.0, 100.0, 0.01, 1e-6,  1e6, 1.0])
        outs = np.array([rl.t.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.cdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.cdf(-1.2345, 6789.0) == pytest.approx(1.0 - rl.t.cdf(1.2345, 6789.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.t.cdf(0.0, 1.0, 0.0, float('inf')) == 0.0
 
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
        xs     = np.array([1e10, -1e10, 100.0, -100.0, 0.0,   0.0,  0.0,   0.0, 1e6])
        dfs    = np.array([25.0,  25.0,  25.0,   25.0,  5.0,   5.0, 10.3, 85.7, 1e6])
        locs   = np.array([ 0.0,   0.0,   0.0,    0.0,  0.0,   0.0,  0.0,  0.0, 0.0])
        scales = np.array([ 1.0,   1.0,   1.0,    1.0, 100.0, 0.01, 1e-6,  1e6, 1.0])
        outs = np.array([rl.t.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.sf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.sf(-1.2345, 6789.0) == pytest.approx(1.0 - rl.t.sf(1.2345, 6789.0), abs=abs_thresh, rel=rel_thresh)
        assert rl.t.sf(0.0, 1.0, 0.0, float('inf')) == 0.0
 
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
            assert rl.t.sf(rl.t.isf(q, df), df) == pytest.approx(q, abs=default_abs_thresh, rel=rel_thresh)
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
        refs = np.array([sc.t.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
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
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95])
        dfs    = np.array([  5.0,        5.0,     10.0,     10.0,  5.0,   5.0,  5.0])
        locs   = np.array([  0.0,        0.0,      0.0,      0.0,  1e6,  -1e6,  0.0])
        scales = np.array([  1.0,        1.0,      1.0,      1.0, 1e-6,   1e6,  1e6])
        outs = np.array([rl.t.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        refs = np.array([sc.t.interval(conf, df, loc, scale) for (conf, df, loc, scale) in zip(confs, dfs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.t.interval(1.0, 2.0, 0.0, 1.0) == sc.t.interval(1.0, 2.0, 0.0, 1.0)
        assert rl.t.interval(0.0, 5.0, 3.0, 2.0) == pytest.approx((3.0, 3.0), abs=abs_thresh, rel=rel_thresh)
 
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