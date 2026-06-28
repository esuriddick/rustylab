#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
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
        dfs    = rng.uniform(0.001, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.001, 1000.0, 1000)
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
        xs     = rng.uniform(-200.0, 200.0, 500)
        dfs    = rng.uniform(0.001, 100.0, 500)
        locs   = rng.uniform(-100.0, 100.0, 500)
        scales = rng.uniform(0.001, 100.0, 500)
        outs = np.array([rl.t.cdf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.cdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, -1e10, 100.0, -100.0, 0.0,   0.0,  0.0,  0.0])
        dfs    = np.array([25.0,  25.0,  25.0,   25.0,  5.0,   5.0, 10.3, 85.7])
        locs   = np.array([ 0.0,   0.0,   0.0,    0.0,  0.0,   0.0,  0.0,  0.0])
        scales = np.array([ 1.0,   1.0,   1.0,    1.0, 100.0, 0.01, 1e-6,  1e6])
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
        xs     = rng.uniform(-200.0, 200.0, 500)
        dfs    = rng.uniform(0.001, 100.0, 500)
        locs   = rng.uniform(-100.0, 100.0, 500)
        scales = rng.uniform(0.001, 100.0, 500)
        outs = np.array([rl.t.sf(x, df, loc, scale) for (x, df, loc, scale) in zip(xs, dfs, locs, scales)])
        refs = sc.t.sf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e10, -1e10, 100.0, -100.0, 0.0,   0.0,  0.0,  0.0])
        dfs    = np.array([25.0,  25.0,  25.0,   25.0,  5.0,   5.0, 10.3, 85.7])
        locs   = np.array([ 0.0,   0.0,   0.0,    0.0,  0.0,   0.0,  0.0,  0.0])
        scales = np.array([ 1.0,   1.0,   1.0,    1.0, 100.0, 0.01, 1e-6,  1e6])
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
        qs     = rng.uniform(0.001, 0.999, 1000)
        dfs    = rng.uniform(0.001, 100.0, 1000)
        locs   = rng.uniform(-100.0, 100.0, 1000)
        scales = rng.uniform(0.001, 1000.0, 1000)
        outs = np.array([rl.t.ppf(q, df, loc, scale) for (q, df, loc, scale) in zip(qs, dfs, locs, scales)])
        refs = sc.t.ppf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([1e-6, 1 - 1e-6, 0.00001, 0.99999, 0.0001,   0.5])
        dfs    = np.array([ 5.0,      5.0,    10.0,    10.0,    0.05, 100.0])
        locs   = np.array([ 0.0,      0.0,     0.0,     0.0,  1000.0,   0.0])
        scales = np.array([ 1.0,      1.0,     1.0,     1.0,   100.0,   1e6])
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