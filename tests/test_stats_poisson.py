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
default_abs_threshhresh = 1e-12
default_rel_thresh = 1e-6

#-----------------------------------------------------------------------------#
# ---- BINOM.RVS(n, p, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestPoissonRVS:
    def test_01(self):
        out = rl.poisson.rvs(2, 0, 3, 123)
        assert len(out) == 3
        assert all(x >= 0 for x in out)

    def test_02(self):
        out1 = rl.poisson.rvs(5, 0, 5, 999)
        out2 = rl.poisson.rvs(5, 0, 5, 999)
        assert out1 == out2

    def test_03(self):
        out = rl.poisson.rvs(3, 5, 100, 42)
        assert all(x >= 5 for x in out)

    def test_04(self):
        out = rl.poisson.rvs(0, 0, 10, 123)
        assert out == [0] * 10

    def test_05(self):
        out = rl.poisson.rvs(10.0, 0, 10, 123)
        assert all(x >= 0 for x in out)

    def test_06(self):
        out = rl.poisson.rvs(0.0, 0, 10, 123)
        assert out == [0] * 10

    def test_07(self):
        lam = 5
        samples = np.array(rl.poisson.rvs(lam, 0, 50000, 123))
        assert np.isclose(samples.mean(), lam, rtol=1e-2)

    def test_08(self):
        lam = 100
        samples = np.array(rl.poisson.rvs(lam, 0, 50000, 123))
        assert np.isclose(samples.mean(), lam, rtol=1e-2)

    def test_09(self):
        lam = 5
        samples = np.array(rl.poisson.rvs(lam, 0, 50000, 123))
        assert np.isclose(samples.var(), lam, rtol=1e-2)

    def test_10(self):
        lam = 100
        samples = np.array(rl.poisson.rvs(lam, 0, 50000, 123))
        assert np.isclose(samples.var(), lam, rtol=1e-2)

    def test_11(self):
        out = rl.poisson.rvs(3.0, 0, 5000, 123)
        assert all(isinstance(x, int) for x in out)

    def test_12(self):
        out = rl.poisson.rvs(1000, 0, 5000, 123)
        assert all(isinstance(x, int) for x in out)

    def test_13(self):
        lam = 20
        out = rl.poisson.rvs(lam, 0, 2000, 123)
        assert all(x >= 0 for x in out)

    def test_14(self):
        with pytest.raises(Exception):
            rl.poisson.rvs(-1.0, 0, 5)

    def test_15(self):
        with pytest.raises(Exception):
            rl.poisson.rvs("abc", 0, 5)

    def test_16(self):
        with pytest.raises(Exception):
            rl.poisson.rvs(5.0, 0, -5)

    def test_17(self):
        with pytest.raises(Exception):
            rl.poisson.rvs(5.0, "abc", 5)
