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
        assert rl.gamma.rvs(2.0, 0.0, 1.0, 5, 123).to_list() == [5.413095188277962, 2.63790245775032, 0.6304136917981381, 1.8977294387504955, 3.156351488722945]
        assert rl.gamma.rvs(1.0, random_state = 123).to_list() == [0.9431259821128833]
        assert rl.gamma.rvs(3.0, 0.0, 2.0, random_state = 123).to_list() == [14.02255661278178]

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
