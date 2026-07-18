#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
from rustylab import stats as rl
import numpy as np
from scipy import stats as sc

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6

class TestNormExamples:
    def test_rvs(self):
        assert rl.expon.rvs(0, 1, 5, 123).to_list() == [2.7938613732359556, 0.813505434786042, 0.5854391226485987, 0.09099264060173368, 1.6999775197620859]
        assert rl.expon.rvs(1, random_state = 123).to_list() == [3.7938613732359556]
        assert rl.expon.rvs(0, 2, random_state = 123).to_list() == [5.587722746471911]

#-----------------------------------------------------------------------------#
# ---- EXPON.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestExponRVS:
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
            out = rl.expon.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for loc, scale, seed in zip(locs, scales, seeds):
            out1 = rl.expon.rvs(loc, scale, 50, int(seed)).to_numpy()
            out2 = rl.expon.rvs(loc, scale, 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for loc, scale, seed in zip(locs, scales, seeds):
            samples = np.array(rl.expon.rvs(loc, scale, n, int(seed)))
            var     = scale ** 2
            mu4     = 9 * var ** 2
            se_mean = scale / np.sqrt(n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + scale)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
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
            out = rl.expon.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(loc, 1, 5)
 
    def test_05(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, scale, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, 1, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, 1, 5, random_state)
