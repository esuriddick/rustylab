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
# ---- EXPON.RVS(df, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestExponRVS:
    def test_01(self):
        assert len(rl.expon.rvs(0, 1, 10, 123)) == 10

    def test_02(self):
        out1 = rl.expon.rvs(1, 5, 100, 999)
        out2 = rl.expon.rvs(1, 5, 100, 999)
        assert np.array_equal(out1, out2)

    def test_03(self):
        out = rl.expon.rvs(0, 0, 10, 123)
        assert np.array_equal(out, np.array([0] * 10))

    def test_04(self):
        out = rl.expon.rvs(10, 0, 10, 123)
        assert np.array_equal(out, np.array([10] * 10))

    def test_05(self):
        out = rl.expon.rvs(2, 0, 10, 123)
        assert np.array_equal(out, np.array([2] * 10))

    def test_06(self):
        loc, scale = 3, 0.25
        samples = np.array(rl.expon.rvs(loc, scale, 100000, 123))
        assert samples.mean() == pytest.approx(loc + scale, abs = 1e-2, rel=1e-2)

    def test_07(self):
        loc, scale = -6, 0.5
        samples = np.array(rl.expon.rvs(loc, scale, 100000, 123))
        assert samples.mean() == pytest.approx(loc + scale, abs = 1e-2, rel=1e-2)

    def test_08(self):
        loc, scale = 3, 0.25
        samples = np.array(rl.expon.rvs(loc, scale, 100000, 123))
        assert samples.var() == pytest.approx(scale ** 2, abs = 1e-2, rel=1e-2)

    def test_09(self):
        loc, scale = -6, 0.5
        samples = np.array(rl.expon.rvs(loc, scale, 100000, 123))
        assert samples.var() == pytest.approx(scale ** 2, abs = 1e-2, rel=1e-2)

    def test_10(self):
        out = rl.expon.rvs(3.0, 2.0, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_11(self):
        out = rl.expon.rvs(1000, 10, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_12(self):
        with pytest.raises(Exception):
            rl.expon.rvs("abc", 1, 5)

    def test_13(self):
        with pytest.raises(Exception):
            rl.expon.rvs(float("inf"), 1, 5)

    def test_14(self):
        with pytest.raises(Exception):
            rl.expon.rvs(float("nan"), 1, 5)

    def test_15(self):
        with pytest.raises(Exception):
            rl.expon.rvs(2, "abc", 5)

    def test_16(self):
        with pytest.raises(Exception):
            rl.expon.rvs(2, float("inf"), 5)

    def test_17(self):
        with pytest.raises(Exception):
            rl.expon.rvs(2, float("nan"), 5)
