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
class TestBinomRVS:
    def test_01(self):
        out = rl.binom.rvs(20, 0.1, 0, 3, 123)
        assert len(out) == 3
        assert all(0 <= x <= 20 for x in out)

    def test_02(self):
        out1 = rl.binom.rvs(50, 0.3, 0, 5, 999)
        out2 = rl.binom.rvs(50, 0.3, 0, 5, 999)
        assert out1 == out2

    def test_03(self):
        out = rl.binom.rvs(10, 0.5, 5, 100, 42)
        assert all(5 <= x <= 15 for x in out)

    def test_04(self):
        out = rl.binom.rvs(20, 0.0, 0, 10, 123)
        assert out == [0] * 10

    def test_05(self):
        out = rl.binom.rvs(20, 1.0, 0, 10, 123)
        assert out == [20] * 10

    def test_06(self):
        out = rl.binom.rvs(0, 0.5, 0, 10, 123)
        assert out == [0] * 10

    def test_07(self):
        n, p = 200, 0.3
        samples = np.array(rl.binom.rvs(n, p, 0, 20000, 123))
        assert np.isclose(samples.mean(), n * p, rtol=1e-2)

    def test_08(self):
        n, p = 200, 0.3
        samples = np.array(rl.binom.rvs(n, p, 0, 20000, 123))
        assert np.isclose(samples.var(), n * p * (1 - p), rtol=1e-2)

    def test_09(self):
        out = rl.binom.rvs(100, 0.2, 0, 5000, 123)
        assert all(x >= 0 for x in out)

    def test_10(self):
        out = rl.binom.rvs(100, 0.2, 0, 5000, 123)
        assert all(x <= 100 for x in out)

    def test_11(self):
        out = rl.binom.rvs(100, 0.2, 10, 5000, 123)
        assert all(10 <= x <= 110 for x in out)

    def test_12(self):
        n, p = 20, 0.1
        out = rl.binom.rvs(n, p, 0, 2000, 123)
        assert all(0 <= x <= n for x in out)

    def test_13(self):
        n, p = 200, 0.3
        out = rl.binom.rvs(n, p, 0, 2000, 123)
        assert all(0 <= x <= n for x in out)

    def test_14(self):
        with pytest.raises(Exception):
            rl.binom.rvs(10, -0.1, 0, 5)

    def test_15(self):
        with pytest.raises(Exception):
            rl.binom.rvs(10, 1.1, 0, 5)

    def test_16(self):
        with pytest.raises(Exception):
            rl.binom.rvs(10, 0.5, 0, -5)

    def test_17(self):
        with pytest.raises(Exception):
            rl.binom.rvs(10, 0.5, "abc", 5)

#-----------------------------------------------------------------------------#
# ---- BINOM.PMF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomPMF:
    def test_01(self):
        assert rl.binom.pmf(0, 0, 0.5) == pytest.approx(sc.binom.pmf(0, 0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        assert rl.binom.pmf(0, 1, 0.5) == pytest.approx(sc.binom.pmf(0, 1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.binom.pmf(1, 1, 0.5) == pytest.approx(sc.binom.pmf(1, 1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.binom.pmf(2, 5, 0.3) == pytest.approx(sc.binom.pmf(2, 5, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.binom.pmf(3, 10, 0.1) == pytest.approx(sc.binom.pmf(3, 10, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.binom.pmf(170, 170, 0.5) == pytest.approx(sc.binom.pmf(170, 170, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        assert rl.binom.pmf(171, 200, 0.5) == pytest.approx(sc.binom.pmf(171, 200, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.binom.pmf(50, 200, 0.2) == pytest.approx(sc.binom.pmf(50, 200, 0.2), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        assert rl.binom.pmf(0, 20, 0.0) == pytest.approx(sc.binom.pmf(0, 20, 0.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        assert rl.binom.pmf(20, 20, 1.0) == pytest.approx(sc.binom.pmf(20, 20, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        assert rl.binom.pmf(10, 20, 1e-12) == pytest.approx(sc.binom.pmf(10, 20, 1e-12), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        assert rl.binom.pmf(10, 20, 1 - 1e-12) == pytest.approx(sc.binom.pmf(10, 20, 1 - 1e-12), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        assert rl.binom.pmf(300, 500, 0.5) == pytest.approx(sc.binom.pmf(300, 500, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.binom.pmf(5, 1000, 0.01) == pytest.approx(sc.binom.pmf(5, 1000, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        assert rl.binom.pmf(900, 1000, 0.9) == pytest.approx(sc.binom.pmf(900, 1000, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        assert rl.binom.pmf(171, 200, 0.8) == pytest.approx(sc.binom.pmf(171, 200, 0.8), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        assert rl.binom.pmf(171, 200, 0.9) == pytest.approx(sc.binom.pmf(171, 200, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        assert rl.binom.pmf(5, 10, 0.5, loc = 2) == pytest.approx(sc.binom.pmf(5, 10, 0.5, 2), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        assert rl.binom.pmf(100, 200, 0.3, loc = 50) == pytest.approx(sc.binom.pmf(100, 200, 0.3, 50), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        assert rl.binom.pmf(170, 300, 0.4, loc = 100) == pytest.approx(sc.binom.pmf(170, 300, 0.4, 100), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        n = 200
        p = 0.3
        ks = np.random.RandomState(101).randint(0, n + 1, 200)
        outs = np.array([rl.binom.pmf(int(k), n, p, 0) for k in ks])
        refs = sc.binom.pmf(ks, n, p)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.binom.pmf(5, 10, -0.1)

    def test_23(self):
        with pytest.raises(Exception):
            rl.binom.pmf(5, 10, 1.1)

    def test_24(self):
        with pytest.raises(Exception):
            rl.binom.pmf(0, 10, 0.5, loc = 1)

    def test_25(self):
        with pytest.raises(Exception):
            rl.binom.pmf(20, 10, 0.5, loc = 5)

#-----------------------------------------------------------------------------#
# ---- BINOM.CDF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomCDF:
    def test_01(self):
        assert rl.binom.cdf(0, 0, 0.5) == pytest.approx(sc.binom.cdf(0, 0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        assert rl.binom.cdf(0, 1, 0.5) == pytest.approx(sc.binom.cdf(0, 1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.binom.cdf(1, 1, 0.5) == pytest.approx(sc.binom.cdf(1, 1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.binom.cdf(2, 5, 0.3) == pytest.approx(sc.binom.cdf(2, 5, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.binom.cdf(3, 10, 0.1) == pytest.approx(sc.binom.cdf(3, 10, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.binom.cdf(170, 170, 0.5) == pytest.approx(sc.binom.cdf(170, 170, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        assert rl.binom.cdf(171, 200, 0.5) == pytest.approx(sc.binom.cdf(171, 200, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.binom.cdf(50, 200, 0.2) == pytest.approx(sc.binom.cdf(50, 200, 0.2), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        assert rl.binom.cdf(0, 20, 0.0) == pytest.approx(sc.binom.cdf(0, 20, 0.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        assert rl.binom.cdf(20, 20, 1.0) == pytest.approx(sc.binom.cdf(20, 20, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        assert rl.binom.cdf(10, 20, 1e-12) == pytest.approx(sc.binom.cdf(10, 20, 1e-12), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        assert rl.binom.cdf(10, 20, 1 - 1e-12) == pytest.approx(sc.binom.cdf(10, 20, 1 - 1e-12), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        assert rl.binom.cdf(300, 500, 0.5) == pytest.approx(sc.binom.cdf(300, 500, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.binom.cdf(5, 1000, 0.01) == pytest.approx(sc.binom.cdf(5, 1000, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        assert rl.binom.cdf(900, 1000, 0.9) == pytest.approx(sc.binom.cdf(900, 1000, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        assert rl.binom.cdf(171, 200, 0.8) == pytest.approx(sc.binom.cdf(171, 200, 0.8), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        assert rl.binom.cdf(171, 200, 0.9) == pytest.approx(sc.binom.cdf(171, 200, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        assert rl.binom.cdf(5, 10, 0.5, loc=2) == pytest.approx(sc.binom.cdf(5, 10, 0.5, 2), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        assert rl.binom.cdf(100, 200, 0.3, loc=50) == pytest.approx(sc.binom.cdf(100, 200, 0.3, 50), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        assert rl.binom.cdf(170, 300, 0.4, loc=100) == pytest.approx(sc.binom.cdf(170, 300, 0.4, 100), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        n = 200
        p = 0.3
        ks = np.random.RandomState(101).randint(0, n + 1, 200)
        outs = np.array([rl.binom.cdf(int(k), n, p, 0) for k in ks])
        refs = sc.binom.cdf(ks, n, p)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.binom.cdf(5, 10, -0.1)

    def test_23(self):
        with pytest.raises(Exception):
            rl.binom.cdf(5, 10, 1.1)

    def test_24(self):
        with pytest.raises(Exception):
            rl.binom.cdf(0, 10, 0.5, loc = 1)

#-----------------------------------------------------------------------------#
# ---- BINOM.SF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomSF:
    def test_01(self):
        assert rl.binom.sf(0, 0, 0.5) == pytest.approx(sc.binom.sf(0, 0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        assert rl.binom.sf(0, 1, 0.5) == pytest.approx(sc.binom.sf(0, 1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.binom.sf(1, 1, 0.5) == pytest.approx(sc.binom.sf(1, 1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.binom.sf(2, 5, 0.3) == pytest.approx(sc.binom.sf(2, 5, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.binom.sf(3, 10, 0.1) == pytest.approx(sc.binom.sf(3, 10, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.binom.sf(170, 170, 0.5) == pytest.approx(sc.binom.sf(170, 170, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        assert rl.binom.sf(171, 200, 0.5) == pytest.approx(sc.binom.sf(171, 200, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.binom.sf(50, 200, 0.2) == pytest.approx(sc.binom.sf(50, 200, 0.2), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        assert rl.binom.sf(0, 20, 0.0) == pytest.approx(sc.binom.sf(0, 20, 0.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        assert rl.binom.sf(20, 20, 1.0) == pytest.approx(sc.binom.sf(20, 20, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        assert rl.binom.sf(10, 20, 1e-12) == pytest.approx(sc.binom.sf(10, 20, 1e-12), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        assert rl.binom.sf(10, 20, 1 - 1e-12) == pytest.approx(sc.binom.sf(10, 20, 1 - 1e-12), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        assert rl.binom.sf(300, 500, 0.5) == pytest.approx(sc.binom.sf(300, 500, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.binom.sf(5, 1000, 0.01) == pytest.approx(sc.binom.sf(5, 1000, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        assert rl.binom.sf(900, 1000, 0.9) == pytest.approx(sc.binom.sf(900, 1000, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        assert rl.binom.sf(171, 200, 0.8) == pytest.approx(sc.binom.sf(171, 200, 0.8), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        assert rl.binom.sf(171, 200, 0.9) == pytest.approx(sc.binom.sf(171, 200, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        assert rl.binom.sf(5, 10, 0.5, loc=2) == pytest.approx(sc.binom.sf(5, 10, 0.5, 2), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        assert rl.binom.sf(100, 200, 0.3, loc=50) == pytest.approx(sc.binom.sf(100, 200, 0.3, 50), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        assert rl.binom.sf(170, 300, 0.4, loc=100) == pytest.approx(sc.binom.sf(170, 300, 0.4, 100), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        n = 200
        p = 0.3
        ks = np.random.RandomState(101).randint(0, n + 1, 200)
        outs = np.array([rl.binom.sf(int(k), n, p, 0) for k in ks])
        refs = sc.binom.sf(ks, n, p)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.binom.sf(5, 10, -0.1)

    def test_23(self):
        with pytest.raises(Exception):
            rl.binom.sf(5, 10, 1.1)

    def test_24(self):
        with pytest.raises(Exception):
            rl.binom.sf(0, 10, 0.5, loc = 1)

#-----------------------------------------------------------------------------#
# ---- BINOM.PPF(q, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomPPF:
    def test_01(self):
        assert rl.binom.ppf(0.8125, 5, 0.5, 0) == sc.binom.ppf(0.8125, 5, 0.5, 0)

    def test_02(self):
        assert rl.binom.ppf(0.8125, 5, 0.5, 1) == sc.binom.ppf(0.8125, 5, 0.5, 1)

    def test_03(self):
        assert rl.binom.ppf(0.0, 20, 0.3, 0) == 0

    def test_04(self):
        assert rl.binom.ppf(1.0, 20, 0.3, 0) == sc.binom.ppf(1.0, 20, 0.3, 0)

    def test_05(self):
        assert rl.binom.ppf(0.5, 20, 0.0, 0) == sc.binom.ppf(0.5, 20, 0.0, 0)

    def test_06(self):
        assert rl.binom.ppf(0.5, 20, 1.0, 0) == sc.binom.ppf(0.5, 20, 1.0, 0)

    def test_07(self):
        assert rl.binom.ppf(0.5, 20, 0.0, 5) == sc.binom.ppf(0.5, 20, 0.0, 5)

    def test_08(self):
        assert rl.binom.ppf(0.5, 20, 1.0, 5) == sc.binom.ppf(0.5, 20, 1.0, 5)

    def test_09(self):
        assert rl.binom.ppf(0.75, 20, 0.75) == sc.binom.ppf(0.75, 20, 0.75)

    def test_10(self):
        assert rl.binom.ppf(0.123456789, 50, 0.33) == sc.binom.ppf(0.123456789, 50, 0.33)

    def test_11(self):
        assert rl.binom.ppf(0.999999, 100, 0.2) == sc.binom.ppf(0.999999, 100, 0.2)

    def test_12(self):
        assert rl.binom.ppf(0.000001, 100, 0.2) == sc.binom.ppf(0.000001, 100, 0.2)

    def test_13(self):
        assert rl.binom.ppf(0.8125, 5, 0.5, 10) == sc.binom.ppf(0.8125, 5, 0.5, 10)

    def test_14(self):
        with pytest.raises(Exception):
            rl.binom.ppf(-0.1, 10, 0.5, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.binom.ppf(1.1, 10, 0.5, 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.binom.ppf(0.5, 10, -0.1, 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.binom.ppf(0.5, 10, 1.1, 0)

    def test_18(self):
        with pytest.raises(Exception):
            rl.binom.ppf(0.5, 10, 0.5, "abc")

    def test_19(self):
        qs = np.linspace(0, 1, 101)[1:] # Skip q = 0 due to SciPy's behaviour
        n = 30
        p = 0.4
        outs = np.array([rl.binom.ppf(float(q), n, p, 0) for q in qs])
        refs = sc.binom.ppf(qs, n, p)
        assert np.all(outs == refs)

    def test_20(self):
        n = 200
        p = 0.3
        qs = np.random.RandomState(123).rand(200)
        outs = np.array([rl.binom.ppf(float(q), n, p, 0) for q in qs])
        refs = sc.binom.ppf(qs, n, p)
        assert np.all(outs == refs)

#-----------------------------------------------------------------------------#
# ---- BINOM.MEDIAN(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomMedian:
    def test_01(self):
        assert rl.binom.median(21, 0.5, 0) == sc.binom.median(21, 0.5, 0)

    def test_02(self):
        assert rl.binom.median(20, 0.5, 0) == sc.binom.median(20, 0.5, 0)

    def test_03(self):
        assert rl.binom.median(21, 0.5, 5) == sc.binom.median(21, 0.5, 5)

    def test_04(self):
        assert rl.binom.median(20, 0.25, 0) == sc.binom.median(20, 0.25, 0)

    def test_05(self):
        assert rl.binom.median(20, 0.25, 10) == sc.binom.median(20, 0.25, 10)

    def test_06(self):
        assert rl.binom.median(20, 0.0, 0) == sc.binom.median(20, 0.0, 0)

    def test_07(self):
        assert rl.binom.median(20, 1.0, 0) == sc.binom.median(20, 1.0, 0)

    def test_08(self):
        assert rl.binom.median(20, 0.0, 5) == sc.binom.median(20, 0.0, 5)

    def test_09(self):
        assert rl.binom.median(20, 1.0, 5) == sc.binom.median(20, 1.0, 5)

    def test_10(self):
        assert rl.binom.median(20, 0.3, 0) == sc.binom.median(20, 0.3)

    def test_11(self):
        assert rl.binom.median(50, 0.33, 0) == sc.binom.median(50, 0.33)

    def test_12(self):
        assert rl.binom.median(100, 0.2, 0) == sc.binom.median(100, 0.2)

    def test_13(self):
        assert rl.binom.median(5, 0.5, 10) == sc.binom.median(5, 0.5, 10)

    def test_14(self):
        with pytest.raises(Exception):
            rl.binom.median(10, -0.1, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.binom.median(10, 1.1, 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.binom.median(10, float("inf"), 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.binom.median(10, 0.5, "abc")

    def test_18(self):
        with pytest.raises(Exception):
            rl.binom.median("abc", 0.5, 0.0)

    def test_19(self):
        ns = [5, 10, 20, 50]
        ps = [0.1, 0.3, 0.5, 0.8]
        for n in ns:
            for p in ps:
                assert rl.binom.median(n, p) == sc.binom.median(n, p)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            n = rng.randint(1, 200)
            p = rng.rand()
            loc = rng.randint(-5, 5)
            assert rl.binom.median(n, p, loc) == sc.binom.median(n, p, loc)

#-----------------------------------------------------------------------------#
# ---- BINOM.MEAN(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomMean:
    def test_01(self):
        assert rl.binom.mean(21, 0.5, 0) == sc.binom.mean(21, 0.5, 0)

    def test_02(self):
        assert rl.binom.mean(20, 0.5, 0) == sc.binom.mean(20, 0.5, 0)

    def test_03(self):
        assert rl.binom.mean(21, 0.5, 5) == sc.binom.mean(21, 0.5, 5)

    def test_04(self):
        assert rl.binom.mean(20, 0.25, 0) == sc.binom.mean(20, 0.25, 0)

    def test_05(self):
        assert rl.binom.mean(20, 0.25, 10) == sc.binom.mean(20, 0.25, 10)

    def test_06(self):
        assert rl.binom.mean(20, 0.0, 0) == sc.binom.mean(20, 0.0, 0)

    def test_07(self):
        assert rl.binom.mean(20, 1.0, 0) == sc.binom.mean(20, 1.0, 0)

    def test_08(self):
        assert rl.binom.mean(20, 0.0, 5) == sc.binom.mean(20, 0.0, 5)

    def test_09(self):
        assert rl.binom.mean(20, 1.0, 5) == sc.binom.mean(20, 1.0, 5)

    def test_10(self):
        assert rl.binom.mean(20, 0.3, 0) == sc.binom.mean(20, 0.3)

    def test_11(self):
        assert rl.binom.mean(50, 0.33, 0) == sc.binom.mean(50, 0.33)

    def test_12(self):
        assert rl.binom.mean(100, 0.2, 0) == sc.binom.mean(100, 0.2)

    def test_13(self):
        assert rl.binom.mean(5, 0.5, 10) == sc.binom.mean(5, 0.5) + 10

    def test_14(self):
        with pytest.raises(Exception):
            rl.binom.mean(10, -0.1, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.binom.mean(10, 1.1, 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.binom.mean(10, float("inf"), 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.binom.mean(10, 0.5, "abc")

    def test_18(self):
        with pytest.raises(Exception):
            rl.binom.mean("abc", 0.5, 0.0)

    def test_19(self):
        ns = [5, 10, 20, 50]
        ps = [0.1, 0.3, 0.5, 0.8]
        for n in ns:
            for p in ps:
                assert rl.binom.mean(n, p) == sc.binom.mean(n, p)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            n = rng.randint(1, 200)
            p = rng.rand()
            loc = rng.randint(-5, 5)
            assert rl.binom.mean(n, p, loc) == sc.binom.mean(n, p, loc)

#-----------------------------------------------------------------------------#
# ---- BINOM.VAR(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomVar:
    def test_01(self):
        assert rl.binom.var(21, 0.5, 0) == sc.binom.var(21, 0.5, 0)

    def test_02(self):
        assert rl.binom.var(20, 0.5, 0) == sc.binom.var(20, 0.5, 0)

    def test_03(self):
        assert rl.binom.var(21, 0.5, 5) == sc.binom.var(21, 0.5, 5)

    def test_04(self):
        assert rl.binom.var(20, 0.25, 0) == sc.binom.var(20, 0.25, 0)

    def test_05(self):
        assert rl.binom.var(20, 0.25, 10) == sc.binom.var(20, 0.25, 10)

    def test_06(self):
        assert rl.binom.var(20, 0.0, 0) == sc.binom.var(20, 0.0, 0)

    def test_07(self):
        assert rl.binom.var(20, 1.0, 0) == sc.binom.var(20, 1.0, 0)

    def test_08(self):
        assert rl.binom.var(20, 0.0, 5) == sc.binom.var(20, 0.0, 5)

    def test_09(self):
        assert rl.binom.var(20, 1.0, 5) == sc.binom.var(20, 1.0, 5)

    def test_10(self):
        assert rl.binom.var(20, 0.3, 0) == sc.binom.var(20, 0.3)

    def test_11(self):
        assert rl.binom.var(50, 0.33, 0) == sc.binom.var(50, 0.33)

    def test_12(self):
        assert rl.binom.var(100, 0.2, 0) == sc.binom.var(100, 0.2)

    def test_13(self):
        assert rl.binom.var(5, 0.5, 10) == sc.binom.var(5, 0.5)

    def test_14(self):
        with pytest.raises(Exception):
            rl.binom.var(10, -0.1, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.binom.var(10, 1.1, 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.binom.var(10, float("inf"), 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.binom.var(10, 0.5, "abc")

    def test_18(self):
        with pytest.raises(Exception):
            rl.binom.var("abc", 0.5, 0.0)

    def test_19(self):
        ns = [5, 10, 20, 50]
        ps = [0.1, 0.3, 0.5, 0.8]
        for n in ns:
            for p in ps:
                assert rl.binom.var(n, p) == pytest.approx(sc.binom.var(n, p), rel=rel_thresh, abs=abs_thresh)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            n = rng.randint(1, 200)
            p = rng.rand()
            loc = rng.randint(-5, 5)
            assert rl.binom.var(n, p, loc) == pytest.approx(sc.binom.var(n, p, loc), rel=rel_thresh, abs=abs_thresh)

#-----------------------------------------------------------------------------#
# ---- BINOM.STD(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomStd:
    def test_01(self):
        assert rl.binom.std(21, 0.5, 0) == sc.binom.std(21, 0.5, 0)

    def test_02(self):
        assert rl.binom.std(20, 0.5, 0) == sc.binom.std(20, 0.5, 0)

    def test_03(self):
        assert rl.binom.std(21, 0.5, 5) == sc.binom.std(21, 0.5, 5)

    def test_04(self):
        assert rl.binom.std(20, 0.25, 0) == sc.binom.std(20, 0.25, 0)

    def test_05(self):
        assert rl.binom.std(20, 0.25, 10) == sc.binom.std(20, 0.25, 10)

    def test_06(self):
        assert rl.binom.std(20, 0.0, 0) == sc.binom.std(20, 0.0, 0)

    def test_07(self):
        assert rl.binom.std(20, 1.0, 0) == sc.binom.std(20, 1.0, 0)

    def test_08(self):
        assert rl.binom.std(20, 0.0, 5) == sc.binom.std(20, 0.0, 5)

    def test_09(self):
        assert rl.binom.std(20, 1.0, 5) == sc.binom.std(20, 1.0, 5)

    def test_10(self):
        assert rl.binom.std(20, 0.3, 0) == pytest.approx(sc.binom.std(20, 0.3), rel=rel_thresh, abs=abs_thresh)

    def test_11(self):
        assert rl.binom.std(50, 0.33, 0) == sc.binom.std(50, 0.33)

    def test_12(self):
        assert rl.binom.std(100, 0.2, 0) == sc.binom.std(100, 0.2)

    def test_13(self):
        assert rl.binom.std(5, 0.5, 10) == sc.binom.std(5, 0.5)

    def test_14(self):
        with pytest.raises(Exception):
            rl.binom.std(10, -0.1, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.binom.std(10, 1.1, 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.binom.std(10, float("inf"), 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.binom.std(10, 0.5, "abc")

    def test_18(self):
        with pytest.raises(Exception):
            rl.binom.std("abc", 0.5, 0.0)

    def test_19(self):
        ns = [5, 10, 20, 50]
        ps = [0.1, 0.3, 0.5, 0.8]
        for n in ns:
            for p in ps:
                assert rl.binom.std(n, p) == pytest.approx(sc.binom.std(n, p), rel=rel_thresh, abs=abs_thresh)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            n = rng.randint(1, 200)
            p = rng.rand()
            loc = rng.randint(-5, 5)
            assert rl.binom.std(n, p, loc) == pytest.approx(sc.binom.std(n, p, loc), rel=rel_thresh, abs=abs_thresh)

#-----------------------------------------------------------------------------#
# ---- BINOM.INTERVAL(confidence, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomInterval:
    def test_01(self):
        assert rl.binom.interval(0.95, 20, 0.1, 0) == sc.binom.interval(0.95, 20, 0.1, 0)

    def test_02(self):
        assert rl.binom.interval(0.90, 20, 0.75, 0) == sc.binom.interval(0.90, 20, 0.75, 0)

    def test_03(self):
        assert rl.binom.interval(0.80, 5, 0.5, 0) == sc.binom.interval(0.80, 5, 0.5, 0)

    def test_04(self):
        assert rl.binom.interval(0.95, 20, 0.1, 5) == sc.binom.interval(0.95, 20, 0.1, 5)

    def test_05(self):
        assert rl.binom.interval(0.90, 20, 0.75, 10) == sc.binom.interval(0.90, 20, 0.75, 10)

    def test_06(self):
        assert rl.binom.interval(0.99, 20, 0.0, 0) == sc.binom.interval(0.99, 20, 0.0, 0)

    def test_07(self):
        assert rl.binom.interval(0.99, 20, 1.0, 0) == sc.binom.interval(0.99, 20, 1.0, 0)

    def test_08(self):
        assert rl.binom.interval(0.95, 20, 0.0, 5) == sc.binom.interval(0.95, 20, 0.0, 5)

    def test_09(self):
        assert rl.binom.interval(0.95, 20, 1.0, 5) == sc.binom.interval(0.95, 20, 1.0, 5)

    def test_10(self):
        assert rl.binom.interval(0.90, 20, 0.3, 0) == sc.binom.interval(0.90, 20, 0.3, 0)

    def test_11(self):
        assert rl.binom.interval(0.95, 50, 0.33, 0) == sc.binom.interval(0.95, 50, 0.33, 0)

    def test_12(self):
        assert rl.binom.interval(0.95, 100, 0.2, 0) == sc.binom.interval(0.95, 100, 0.2, 0)

    def test_13(self):
        assert rl.binom.interval(0.95, 5, 0.5, 10) == sc.binom.interval(0.95, 5, 0.5, 10)

    def test_14(self):
        with pytest.raises(Exception):
            rl.binom.interval(-0.1, 10, 0.5, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.binom.interval(1.1, 10, 0.5, 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.binom.interval(0.95, 10, -0.1, 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.binom.interval(0.95, 10, 1.1, 0)

    def test_18(self):
        with pytest.raises(Exception):
            rl.binom.interval(0.95, 10, float("inf"), 0)

    def test_19(self):
        with pytest.raises(Exception):
            rl.binom.interval(0.95, 10, 0.5, "abc")

    def test_20(self):
        with pytest.raises(Exception):
            rl.binom.interval(0.95, "abc", 0.5, 0)

    def test_21(self):
        ns = [5, 10, 20, 50]
        ps = [0.1, 0.3, 0.5, 0.8]
        confs = [0.80, 0.90, 0.95]
        for n in ns:
            for p in ps:
                for c in confs:
                    assert rl.binom.interval(c, n, p, 0) == sc.binom.interval(c, n, p, 0)

    def test_22(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            n = rng.randint(1, 200)
            p = rng.rand()
            loc = rng.randint(-5, 5)
            conf = rng.uniform(0.5, 0.999)
            assert rl.binom.interval(conf, n, p, loc) == sc.binom.interval(conf, n, p, loc)
