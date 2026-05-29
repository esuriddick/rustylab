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
# ---- GAMMA.RVS(a, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestGammaRVS:
    def test_01(self):
        out = rl.gamma.rvs(1, 0, 1, 10, 123)
        assert len(out) == 10

    def test_02(self):
        out1 = rl.gamma.rvs(2, 1, 5, 100, 999)
        out2 = rl.gamma.rvs(2, 1, 5, 100, 999)
        assert np.array_equal(out1, out2)

    def test_03(self):
        out = rl.gamma.rvs(20, 0, 0, 10, 123)
        assert np.array_equal(out, np.array([0] * 10))

    def test_04(self):
        out = rl.gamma.rvs(5, 10.0, 0, 10, 123)
        assert np.array_equal(out, np.array([10] * 10))

    def test_05(self):
        out = rl.gamma.rvs(2, 2.0, 0, 10, 123)
        assert np.array_equal(out, np.array([2] * 10))

    def test_06(self):
        a, loc, scale = 2, 5, 2
        samples = np.array(rl.gamma.rvs(a, loc, scale, 100000, 123))
        assert samples.mean() == pytest.approx(loc + a * scale, abs = 1e-2, rel=1e-2)

    def test_07(self):
        a, loc, scale = 5, -2, 1
        samples = np.array(rl.gamma.rvs(a, loc, scale, 100000, 123))
        assert samples.mean() == pytest.approx(loc + a * scale, abs = 1e-2, rel=1e-2)

    def test_08(self):
        a, loc, scale = 10, 5, 2
        samples = np.array(rl.gamma.rvs(a, loc, scale, 100000, 123))
        assert samples.var() == pytest.approx(a * scale ** 2, abs = 1e-2, rel=1e-2)

    def test_09(self):
        a, loc, scale = 7.5, -3, 1
        samples = np.array(rl.gamma.rvs(a, loc, scale, 100000, 123))
        assert samples.var() == pytest.approx(a * scale ** 2, abs = 1e-2, rel=1e-2)

    def test_10(self):
        out = rl.gamma.rvs(20, 3.0, 2.0, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_11(self):
        out = rl.gamma.rvs(1000, 1000, 10, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_13(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(0, 2, 1, 5)

    def test_14(self):
        with pytest.raises(Exception):
            rl.gamma.rvs("abc", 2, 1, 5)

    def test_15(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(float("inf"), 2, 1, 5)

    def test_16(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(float("nan"), 2, 1, 5)

    def test_17(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(5, "abc", 1, 5)

    def test_18(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(5, float("inf"), 1, 5)

    def test_19(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(5, float("nan"), 1, 5)

    def test_20(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(5, 2, -1, 5)

    def test_21(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(5, 2, float("inf"), 5)

    def test_22(self):
        with pytest.raises(Exception):
            rl.gamma.rvs(5, 2, float("nan"), 5)
