#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
from rustylab import stats as rl
from scipy import stats as sc

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
looser_abs_thresh = 1e-12
looser_rel_thresh = 1e-6

#-----------------------------------------------------------------------------#
# ---- BINOM.PMF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomPMF:
    def test_01(self):
        assert rl.binom.pmf(0, 0, 0.5) == pytest.approx(sc.binom.pmf(0, 0, 0.5))

    def test_02(self):
        assert rl.binom.pmf(0, 1, 0.5) == pytest.approx(sc.binom.pmf(0, 1, 0.5))

    def test_03(self):
        assert rl.binom.pmf(1, 1, 0.5) == pytest.approx(sc.binom.pmf(1, 1, 0.5))

    def test_04(self):
        assert rl.binom.pmf(2, 5, 0.3) == pytest.approx(sc.binom.pmf(2, 5, 0.3))

    def test_05(self):
        assert rl.binom.pmf(3, 10, 0.1) == pytest.approx(sc.binom.pmf(3, 10, 0.1))

    def test_06(self):
        assert rl.binom.pmf(170, 170, 0.5) == pytest.approx(sc.binom.pmf(170, 170, 0.5))

    def test_07(self):
        assert rl.binom.pmf(171, 200, 0.5) == pytest.approx(sc.binom.pmf(171, 200, 0.5))

    def test_08(self):
        assert rl.binom.pmf(50, 200, 0.2) == pytest.approx(sc.binom.pmf(50, 200, 0.2))

    def test_09(self):
        assert rl.binom.pmf(0, 20, 0.0) == pytest.approx(sc.binom.pmf(0, 20, 0.0))

    def test_10(self):
        assert rl.binom.pmf(20, 20, 1.0) == pytest.approx(sc.binom.pmf(20, 20, 1.0))

    def test_11(self):
        assert rl.binom.pmf(10, 20, 1e-12) == pytest.approx(sc.binom.pmf(10, 20, 1e-12))

    def test_12(self):
        assert rl.binom.pmf(10, 20, 1 - 1e-12) == pytest.approx(sc.binom.pmf(10, 20, 1 - 1e-12))

    def test_13(self):
        assert rl.binom.pmf(300, 500, 0.5) == pytest.approx(sc.binom.pmf(300, 500, 0.5))

    def test_14(self):
        assert rl.binom.pmf(5, 1000, 0.01) == pytest.approx(sc.binom.pmf(5, 1000, 0.01))

    def test_15(self):
        assert rl.binom.pmf(900, 1000, 0.9) == pytest.approx(sc.binom.pmf(900, 1000, 0.9))

    def test_16(self):
        assert rl.binom.pmf(171, 200, 0.8) == pytest.approx(sc.binom.pmf(171, 200, 0.8))

    def test_17(self):
        assert rl.binom.pmf(171, 200, 0.9) == pytest.approx(sc.binom.pmf(171, 200, 0.9))

    def test_18(self):
        assert rl.binom.pmf(5, 10, 0.5, loc = 2) == pytest.approx(sc.binom.pmf(5, 10, 0.5, 2))

    def test_19(self):
        assert rl.binom.pmf(100, 200, 0.3, loc = 50) == pytest.approx(sc.binom.pmf(100, 200, 0.3, 50))

    def test_20(self):
        assert rl.binom.pmf(170, 300, 0.4, loc = 100) == pytest.approx(sc.binom.pmf(170, 300, 0.4, 100))

    def test_21(self):
        with pytest.raises(Exception):
            rl.binom.pmf(5, 10, -0.1)

    def test_22(self):
        with pytest.raises(Exception):
            rl.binom.pmf(5, 10, 1.1)

    def test_23(self):
        with pytest.raises(Exception):
            rl.binom.pmf(0, 10, 0.5, loc = 1)

    def test_24(self):
        with pytest.raises(Exception):
            rl.binom.pmf(20, 10, 0.5, loc = 5)

class TestBinomCDF:
    def test_01(self):
        assert rl.binom.cdf(0, 0, 0.5) == pytest.approx(sc.binom.cdf(0, 0, 0.5))

    def test_02(self):
        assert rl.binom.cdf(0, 1, 0.5) == pytest.approx(sc.binom.cdf(0, 1, 0.5))

    def test_03(self):
        assert rl.binom.cdf(1, 1, 0.5) == pytest.approx(sc.binom.cdf(1, 1, 0.5))

    def test_04(self):
        assert rl.binom.cdf(2, 5, 0.3) == pytest.approx(sc.binom.cdf(2, 5, 0.3))

    def test_05(self):
        assert rl.binom.cdf(3, 10, 0.1) == pytest.approx(sc.binom.cdf(3, 10, 0.1))

    def test_06(self):
        assert rl.binom.cdf(170, 170, 0.5) == pytest.approx(sc.binom.cdf(170, 170, 0.5))

    def test_07(self):
        assert rl.binom.cdf(171, 200, 0.5) == pytest.approx(sc.binom.cdf(171, 200, 0.5))

    def test_08(self):
        assert rl.binom.cdf(50, 200, 0.2) == pytest.approx(sc.binom.cdf(50, 200, 0.2))

    def test_09(self):
        assert rl.binom.cdf(0, 20, 0.0) == pytest.approx(sc.binom.cdf(0, 20, 0.0))

    def test_10(self):
        assert rl.binom.cdf(20, 20, 1.0) == pytest.approx(sc.binom.cdf(20, 20, 1.0))

    def test_11(self):
        assert rl.binom.cdf(10, 20, 1e-12) == pytest.approx(sc.binom.cdf(10, 20, 1e-12))

    def test_12(self):
        assert rl.binom.cdf(10, 20, 1 - 1e-12) == pytest.approx(sc.binom.cdf(10, 20, 1 - 1e-12))

    def test_13(self):
        assert rl.binom.cdf(300, 500, 0.5) == pytest.approx(sc.binom.cdf(300, 500, 0.5))

    def test_14(self):
        assert rl.binom.cdf(5, 1000, 0.01) == pytest.approx(sc.binom.cdf(5, 1000, 0.01))

    def test_15(self):
        assert rl.binom.cdf(900, 1000, 0.9) == pytest.approx(sc.binom.cdf(900, 1000, 0.9))

    def test_16(self):
        assert rl.binom.cdf(171, 200, 0.8) == pytest.approx(sc.binom.cdf(171, 200, 0.8))

    def test_17(self):
        assert rl.binom.cdf(171, 200, 0.9) == pytest.approx(sc.binom.cdf(171, 200, 0.9))

    def test_18(self):
        assert rl.binom.cdf(5, 10, 0.5, loc=2) == pytest.approx(sc.binom.cdf(5, 10, 0.5, 2))

    def test_19(self):
        assert rl.binom.cdf(100, 200, 0.3, loc=50) == pytest.approx(sc.binom.cdf(100, 200, 0.3, 50))

    def test_20(self):
        assert rl.binom.cdf(170, 300, 0.4, loc=100) == pytest.approx(sc.binom.cdf(170, 300, 0.4, 100))

    def test_21(self):
        with pytest.raises(Exception):
            rl.binom.cdf(5, 10, -0.1)

    def test_22(self):
        with pytest.raises(Exception):
            rl.binom.cdf(5, 10, 1.1)

    def test_23(self):
        with pytest.raises(Exception):
            rl.binom.cdf(0, 10, 0.5, loc = 1)
