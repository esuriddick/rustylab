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
# ---- POISSON.RVS(mu, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestPoissonRVS:
    def test_01(self):
        out = rl.poisson.rvs(2, 0, 3, 123)
        assert len(out) == 3
        assert all(x >= 0 for x in out)

    def test_02(self):
        out1 = rl.poisson.rvs(5, 0, 5, 999)
        out2 = rl.poisson.rvs(5, 0, 5, 999)
        assert np.array_equal(out1, out2)

    def test_03(self):
        out = rl.poisson.rvs(3, 5, 100, 42)
        assert all(x >= 5 for x in out)

    def test_04(self):
        out = rl.poisson.rvs(0, 0, 10, 123)
        assert np.array_equal(out, np.array([0] * 10))

    def test_05(self):
        out = rl.poisson.rvs(10.0, 0, 10, 123)
        assert all(x >= 0 for x in out)

    def test_06(self):
        out = rl.poisson.rvs(0.0, 0, 10, 123)
        assert np.array_equal(out, np.array([0] * 10))

    def test_07(self):
        lam = 5
        samples = np.array(rl.poisson.rvs(lam, 0, 100000, 123))
        assert samples.mean() == pytest.approx(lam, abs=1e-2, rel=1e-2)

    def test_08(self):
        lam = 100
        samples = np.array(rl.poisson.rvs(lam, 0, 100000, 123))
        assert samples.mean() == pytest.approx(lam, abs=1e-2, rel=1e-2)

    def test_09(self):
        lam = 5
        samples = np.array(rl.poisson.rvs(lam, 0, 100000, 123))
        assert samples.var() == pytest.approx(lam, abs=1e-2, rel=1e-2)

    def test_10(self):
        lam = 100
        samples = np.array(rl.poisson.rvs(lam, 0, 100000, 123))
        assert samples.var() == pytest.approx(lam, abs=1e-2, rel=1e-2)

    def test_11(self):
        out = rl.poisson.rvs(3.0, 0, 5000, 123)
        assert all(isinstance(x, np.integer) for x in out)

    def test_12(self):
        out = rl.poisson.rvs(1000, 0, 5000, 123)
        assert all(isinstance(x, np.integer) for x in out)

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

#-----------------------------------------------------------------------------#
# ---- POISSON.PMF(k, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonPMF:
    def test_01(self):
        assert rl.poisson.pmf(0, 0.0) == sc.poisson.pmf(0, 0.0)

    def test_02(self):
        assert rl.poisson.pmf(1, 0.0) == sc.poisson.pmf(1, 0.0)

    def test_03(self):
        assert rl.poisson.pmf(0, 1.0) == sc.poisson.pmf(0, 1.0)

    def test_04(self):
        assert rl.poisson.pmf(3, 2.0) == sc.poisson.pmf(3, 2.0)

    def test_05(self):
        assert rl.poisson.pmf(10, 5.0) == pytest.approx(sc.poisson.pmf(10, 5.0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.poisson.pmf(20, 20.0) == sc.poisson.pmf(20, 20.0)

    def test_07(self):
        assert rl.poisson.pmf(50, 30.0) == pytest.approx(sc.poisson.pmf(50, 30.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.poisson.pmf(100, 80.0) == pytest.approx(sc.poisson.pmf(100, 80.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        assert rl.poisson.pmf(0, 0.0) == sc.poisson.pmf(0, 0.0)

    def test_10(self):
        assert rl.poisson.pmf(5, 1e-12) == sc.poisson.pmf(5, 1e-12)

    def test_11(self):
        assert rl.poisson.pmf(5, 1e6) == sc.poisson.pmf(5, 1e6)

    def test_12(self):
        assert rl.poisson.pmf(100, 1e-12) == sc.poisson.pmf(100, 1e-12)

    def test_13(self):
        assert rl.poisson.pmf(300, 250.0) == pytest.approx(sc.poisson.pmf(300, 250.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.poisson.pmf(5, 0.1) == sc.poisson.pmf(5, 0.1)

    def test_15(self):
        assert rl.poisson.pmf(900, 900.0) == sc.poisson.pmf(900, 900.0)

    def test_16(self):
        assert rl.poisson.pmf(171, 200.0) == pytest.approx(sc.poisson.pmf(171, 200.0), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        assert rl.poisson.pmf(171, 300.0) == pytest.approx(sc.poisson.pmf(171, 300.0), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        assert rl.poisson.pmf(5, 3.0, loc=2) == sc.poisson.pmf(5, 3.0, 2)

    def test_19(self):
        assert rl.poisson.pmf(100, 50.0, loc=50) == pytest.approx(sc.poisson.pmf(100, 50.0, 50), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        assert rl.poisson.pmf(170, 70.0, loc=100) == pytest.approx(sc.poisson.pmf(170, 70.0, 100), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        mu = 4.0
        ks = np.random.RandomState(101).randint(0, 50, 200)
        outs = np.array([rl.poisson.pmf(int(k), mu, 0) for k in ks])
        refs = sc.poisson.pmf(ks, mu)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.poisson.pmf(5, -1.0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.poisson.pmf(5, float("inf"))

    def test_24(self):
        assert rl.poisson.pmf(0, 1.0, loc=1) == 0.0

    def test_25(self):
        assert rl.poisson.pmf(20, 5.0, loc=50) == 0.0

#-----------------------------------------------------------------------------#
# ---- POISSON.CDF(k, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonCDF:
    def test_01(self):
        assert rl.poisson.cdf(0, 0.0) == sc.poisson.cdf(0, 0.0)

    def test_02(self):
        assert rl.poisson.cdf(0, 1.0) == pytest.approx(sc.poisson.cdf(0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.poisson.cdf(1, 1.0) == sc.poisson.cdf(1, 1.0)

    def test_04(self):
        assert rl.poisson.cdf(2, 2.0) == pytest.approx(sc.poisson.cdf(2, 2.0), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.poisson.cdf(5, 5.0) == pytest.approx(sc.poisson.cdf(5, 5.0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.poisson.cdf(10, 10.0) == pytest.approx(sc.poisson.cdf(10, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        assert rl.poisson.cdf(0, 10.0) == pytest.approx(sc.poisson.cdf(0, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.poisson.cdf(100, 100.0) == pytest.approx(sc.poisson.cdf(100, 100.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        assert rl.poisson.cdf(0, 0.0) == sc.poisson.cdf(0, 0.0)

    def test_10(self):
        assert rl.poisson.cdf(1, 0.0) == sc.poisson.cdf(1, 0.0)

    def test_11(self):
        assert rl.poisson.cdf(10, 1e-12) == sc.poisson.cdf(10, 1e-12)

    def test_12(self):
        assert rl.poisson.cdf(10, 1e6) == sc.poisson.cdf(10, 1e6)

    def test_13(self):
        assert rl.poisson.cdf(300, 300.0) == pytest.approx(sc.poisson.cdf(300, 300.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.poisson.cdf(5, 1000.0) == sc.poisson.cdf(5, 1000.0)

    def test_15(self):
        assert rl.poisson.cdf(900, 1000.0) == pytest.approx(sc.poisson.cdf(900, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        assert rl.poisson.cdf(171, 200.0) == pytest.approx(sc.poisson.cdf(171, 200.0), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        assert rl.poisson.cdf(171, 300.0) == pytest.approx(sc.poisson.cdf(171, 300.0), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        assert rl.poisson.cdf(5, 10.0, loc=2) == pytest.approx(sc.poisson.cdf(5, 10.0, 2), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        assert rl.poisson.cdf(100, 200.0, loc=50) == pytest.approx(sc.poisson.cdf(100, 200.0, 50), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        assert rl.poisson.cdf(170, 300.0, loc=100) == pytest.approx(sc.poisson.cdf(170, 300.0, 100), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        mu = 200.0
        ks = np.random.RandomState(101).poisson(mu, 200)
        outs = np.array([rl.poisson.cdf(int(k), mu, 0) for k in ks])
        refs = sc.poisson.cdf(ks, mu)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.poisson.cdf(5, -0.1)

    def test_23(self):
        with pytest.raises(Exception):
            rl.poisson.cdf(5, float('nan'))

    def test_24(self):
        assert rl.poisson.cdf(0, 10.0, loc=1) == sc.poisson.cdf(0, 10.0, 1)

#-----------------------------------------------------------------------------#
# ---- POISSON.SF(k, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonSF:
    def test_01(self):
        assert rl.poisson.sf(0, 0.0) == sc.poisson.sf(0, 0.0)

    def test_02(self):
        assert rl.poisson.sf(0, 1.0) == pytest.approx(sc.poisson.sf(0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.poisson.sf(1, 1.0) == pytest.approx(sc.poisson.sf(1, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.poisson.sf(2, 2.0) == pytest.approx(sc.poisson.sf(2, 2.0), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.poisson.sf(5, 5.0) == pytest.approx(sc.poisson.sf(5, 5.0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.poisson.sf(10, 10.0) == pytest.approx(sc.poisson.sf(10, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        assert rl.poisson.sf(0, 10.0) == sc.poisson.sf(0, 10.0)

    def test_08(self):
        assert rl.poisson.sf(100, 100.0) == pytest.approx(sc.poisson.sf(100, 100.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        assert rl.poisson.sf(0, 0.0) == sc.poisson.sf(0, 0.0)

    def test_10(self):
        assert rl.poisson.sf(1, 0.0) == sc.poisson.sf(1, 0.0)

    def test_11(self):
        assert rl.poisson.sf(10, 1e-12) == sc.poisson.sf(10, 1e-12)

    def test_12(self):
        assert rl.poisson.sf(10, 1e6) == sc.poisson.sf(10, 1e6)

    def test_13(self):
        assert rl.poisson.sf(300, 300.0) == pytest.approx(sc.poisson.sf(300, 300.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.poisson.sf(5, 1000.0) == sc.poisson.sf(5, 1000.0)

    def test_15(self):
        assert rl.poisson.sf(900, 1000.0) == pytest.approx(sc.poisson.sf(900, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        assert rl.poisson.sf(171, 200.0) == pytest.approx(sc.poisson.sf(171, 200.0), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        assert rl.poisson.sf(171, 300.0) == pytest.approx(sc.poisson.sf(171, 300.0), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        assert rl.poisson.sf(5, 10.0, loc=2) == sc.poisson.sf(5, 10.0, 2)

    def test_19(self):
        assert rl.poisson.sf(100, 200.0, loc=50) == sc.poisson.sf(100, 200.0, 50)

    def test_20(self):
        assert rl.poisson.sf(170, 300.0, loc=100) == sc.poisson.sf(170, 300.0, 100)

    def test_21(self):
        mu = 200.0
        ks = np.random.RandomState(101).poisson(mu, 200)
        outs = np.array([rl.poisson.sf(int(k), mu, 0) for k in ks])
        refs = sc.poisson.sf(ks, mu)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.poisson.sf(5, -0.1)

    def test_23(self):
        with pytest.raises(Exception):
            rl.poisson.sf(5, float('nan'))

    def test_24(self):
        assert rl.poisson.sf(0, 10.0, loc=1) == sc.poisson.sf(0, 10.0, 1)

#-----------------------------------------------------------------------------#
# ---- POISSON.PPF(q, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonPPF:
    def test_01(self):
        assert rl.poisson.ppf(0.5, 1.0, 0) == sc.poisson.ppf(0.5, 1.0, 0)

    def test_02(self):
        assert rl.poisson.ppf(0.5, 5.0, 0) == sc.poisson.ppf(0.5, 5.0, 0)

    def test_03(self):
        assert rl.poisson.ppf(0.5, 10.0, 0) == sc.poisson.ppf(0.5, 10.0, 0)

    def test_04(self):
        assert rl.poisson.ppf(0.5, 100.0, 0) == sc.poisson.ppf(0.5, 100.0, 0)

    def test_05(self):
        assert rl.poisson.ppf(0.5, 1000.0, 0) == sc.poisson.ppf(0.5, 1000.0, 0)

    def test_06(self):
        assert rl.poisson.ppf(0.0, 1.0, 0) == 0

    def test_07(self):
        assert rl.poisson.ppf(1.0, 1.0, 0) == sc.poisson.ppf(1.0, 1.0, 0)

    def test_08(self):
        assert rl.poisson.ppf(0.5, 0.0, 0) == sc.poisson.ppf(0.5, 0.0, 0)

    def test_09(self):
        assert rl.poisson.ppf(0.5, 1e-12, 0) == sc.poisson.ppf(0.5, 1e-12, 0)

    def test_10(self):
        assert rl.poisson.ppf(0.5, 1e6, 0) == sc.poisson.ppf(0.5, 1e6, 0)

    def test_11(self):
        assert rl.poisson.ppf(0.25, 1.0, 0) == sc.poisson.ppf(0.25, 1.0, 0)

    def test_12(self):
        assert rl.poisson.ppf(0.75, 1.0, 0) == sc.poisson.ppf(0.75, 1.0, 0)

    def test_13(self):
        assert rl.poisson.ppf(0.5, 1.0, 2) == sc.poisson.ppf(0.5, 1.0, 2)

    def test_14(self):
        assert rl.poisson.ppf(0.5, 10.0, 5) == sc.poisson.ppf(0.5, 10.0, 5)

    def test_15(self):
        assert rl.poisson.ppf(0.5, 100.0, 50) == sc.poisson.ppf(0.5, 100.0, 50)

    def test_16(self):
        assert rl.poisson.ppf(0.5, 1000.0, 500) == sc.poisson.ppf(0.5, 1000.0, 500)

    def test_17(self):
        assert rl.poisson.ppf(0.5, 300.0, 100) == sc.poisson.ppf(0.5, 300.0, 100)

    def test_18(self):
        assert rl.poisson.ppf(0.5, 200.0, 100) == sc.poisson.ppf(0.5, 200.0, 100)

    def test_19(self):
        assert rl.poisson.ppf(0.95, 1.0, 0) == sc.poisson.ppf(0.95, 1.0, 0)

    def test_20(self):
        assert rl.poisson.ppf(0.99, 1.0, 0) == sc.poisson.ppf(0.99, 1.0, 0)

    def test_21(self):
        assert rl.poisson.ppf(0.01, 1.0, 0) == sc.poisson.ppf(0.01, 1.0, 0)

    def test_22(self):
        with pytest.raises(Exception):
            rl.poisson.ppf(0.5, -0.1, 0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.poisson.ppf(0.5, float('nan'), 0)

    def test_24(self):
        with pytest.raises(Exception):
            rl.poisson.ppf(-0.1, 1.0, 0)

    def test_25(self):
        with pytest.raises(Exception):
            rl.poisson.ppf(1.1, 1.0, 0)

    def test_26(self):
        assert rl.poisson.ppf(0.5, 1.0, -1) == sc.poisson.ppf(0.5, 1.0, -1)

    def test_27(self):
        mu = 200.0
        qs = np.random.RandomState(101).uniform(0, 1, 200)
        outs = np.array([rl.poisson.ppf(float(q), mu, 0) for q in qs])
        refs = sc.poisson.ppf(qs, mu)
        assert np.all(outs == refs)

    def test_28(self):
        assert rl.poisson.ppf(0.0, 10.0, 5) == 5

#-----------------------------------------------------------------------------#
# ---- POISSON.MEDIAN(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonMedian:
    def test_01(self):
        assert rl.poisson.median(1.0, 0) == sc.poisson.median(1.0, 0)

    def test_02(self):
        assert rl.poisson.median(2.0, 0) == sc.poisson.median(2.0, 0)

    def test_03(self):
        assert rl.poisson.median(10.0, 0) == sc.poisson.median(10.0, 0)

    def test_04(self):
        assert rl.poisson.median(0.0, 0) == sc.poisson.median(0.0, 0)

    def test_05(self):
        assert rl.poisson.median(0.0001, 0) == sc.poisson.median(0.0001, 0)

    def test_06(self):
        assert rl.poisson.median(100.0, 0) == sc.poisson.median(100.0, 0)

    def test_07(self):
        assert rl.poisson.median(1.0, 5) == sc.poisson.median(1.0, 5)

    def test_08(self):
        assert rl.poisson.median(0.000001, 0) == sc.poisson.median(0.000001, 0)

    def test_09(self):
        assert rl.poisson.median(1e6, 0) == sc.poisson.median(1e6, 0)

    def test_10(self):
        with pytest.raises(Exception):
            rl.poisson.median(-1.0, 0)

    def test_11(self):
        with pytest.raises(Exception):
            rl.poisson.median(float('inf'), 0)
    
    def test_12(self):
        with pytest.raises(Exception):
            rl.poisson.median(float('nan'), 0)

    def test_13(self):
        assert rl.poisson.median(2.0, -3) == sc.poisson.median(2.0, -3)

    def test_14(self):
        assert rl.poisson.median(0.5, 0) == sc.poisson.median(0.5, 0)

    def test_15(self):
        assert rl.poisson.median(1.5, 0) == sc.poisson.median(1.5, 0)

    def test_16(self):
        assert rl.poisson.median(9.9, 0) == sc.poisson.median(9.9, 0)

    def test_17(self):
        assert rl.poisson.median(1.9999, 0) == sc.poisson.median(1.9999, 0)

    def test_18(self):
        assert rl.poisson.median(2.0001, 0) == sc.poisson.median(2.0001, 0)

    def test_19(self):
        assert rl.poisson.median(1e6, -5) == sc.poisson.median(1e6, -5)

    def test_20(self):
        mus = [0.1, 1.0, 5.0, 20.0]
        locs = [0, 5, -3, 10]
        for mu, loc in zip(mus, locs):
            result = rl.poisson.median(mu, loc)
            expected = sc.poisson.median(mu, loc)
            assert result == expected

    def test_21(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            mu = rng.uniform(0.1, 50.0)
            loc = rng.randint(-20, 20)
            result = rl.poisson.median(mu, loc)
            expected = sc.poisson.median(mu, loc)
            assert result == expected

#-----------------------------------------------------------------------------#
# ---- POISSON.MEAN(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonMean:
    def test_01(self):
        assert rl.poisson.mean(1.0, 0) == sc.poisson.mean(1.0, 0)

    def test_02(self):
        assert rl.poisson.mean(2.0, 0) == sc.poisson.mean(2.0, 0)

    def test_03(self):
        assert rl.poisson.mean(10.0, 0) == sc.poisson.mean(10.0, 0)

    def test_04(self):
        assert rl.poisson.mean(0.0, 0) == sc.poisson.mean(0.0, 0)

    def test_05(self):
        assert rl.poisson.mean(0.0001, 0) == sc.poisson.mean(0.0001, 0)

    def test_06(self):
        assert rl.poisson.mean(100.0, 0) == sc.poisson.mean(100.0, 0)

    def test_07(self):
        assert rl.poisson.mean(1.0, 5) == sc.poisson.mean(1.0, 5)

    def test_08(self):
        assert rl.poisson.mean(0.000001, 0) == sc.poisson.mean(0.000001, 0)

    def test_09(self):
        assert rl.poisson.mean(1e6, 0) == sc.poisson.mean(1e6, 0)

    def test_10(self):
        with pytest.raises(Exception):
            rl.poisson.mean(-1.0, 0)

    def test_11(self):
        with pytest.raises(Exception):
            rl.poisson.mean(float('inf'), 0)

    def test_12(self):
        with pytest.raises(Exception):
            rl.poisson.mean(float('nan'), 0)

    def test_13(self):
        assert rl.poisson.mean(2.0, -3) == sc.poisson.mean(2.0, -3)

    def test_14(self):
        assert rl.poisson.mean(0.5, 0) == sc.poisson.mean(0.5, 0)

    def test_15(self):
        assert rl.poisson.mean(1.5, 0) == sc.poisson.mean(1.5, 0)

    def test_16(self):
        assert rl.poisson.mean(9.9, 0) == sc.poisson.mean(9.9, 0)

    def test_17(self):
        assert rl.poisson.mean(1.9999, 0) == sc.poisson.mean(1.9999, 0)

    def test_18(self):
        assert rl.poisson.mean(2.0001, 0) == sc.poisson.mean(2.0001, 0)

    def test_19(self):
        assert rl.poisson.mean(1e6, -5) == sc.poisson.mean(1e6, -5)

    def test_20(self):
        mus = [0.1, 1.0, 5.0, 20.0]
        locs = [0, 5, -3, 10]
        for mu, loc in zip(mus, locs):
            result = rl.poisson.mean(mu, loc)
            expected = sc.poisson.mean(mu, loc)
            assert result == expected

    def test_21(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            mu = rng.uniform(0.1, 50.0)
            loc = rng.randint(-20, 20)
            result = rl.poisson.mean(mu, loc)
            expected = sc.poisson.mean(mu, loc)
            assert result == expected

#-----------------------------------------------------------------------------#
# ---- POISSON.VAR(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonVar:
    def test_01(self):
        assert rl.poisson.var(1.0) == sc.poisson.var(1.0)

    def test_02(self):
        assert rl.poisson.var(2.0) == sc.poisson.var(2.0)

    def test_03(self):
        assert rl.poisson.var(10.0) == sc.poisson.var(10.0)

    def test_04(self):
        assert rl.poisson.var(0.0) == sc.poisson.var(0.0)

    def test_05(self):
        assert rl.poisson.var(0.0001) == sc.poisson.var(0.0001)

    def test_06(self):
        assert rl.poisson.var(100.0) == sc.poisson.var(100.0)

    def test_07(self):
        assert rl.poisson.var(1e6) == sc.poisson.var(1e6)

    def test_08(self):
        assert rl.poisson.var(0.000001) == sc.poisson.var(0.000001)

    def test_09(self):
        assert rl.poisson.var(0.5) == sc.poisson.var(0.5)

    def test_10(self):
        with pytest.raises(Exception):
            rl.poisson.var(-1.0)

    def test_11(self):
        with pytest.raises(Exception):
            rl.poisson.var(float('inf'))

    def test_12(self):
        with pytest.raises(Exception):
            rl.poisson.var(float('nan'))

    def test_13(self):
        assert rl.poisson.var(1.5, 5) == sc.poisson.var(1.5, 5)

    def test_14(self):
        assert rl.poisson.var(9.9) == sc.poisson.var(9.9)

    def test_15(self):
        assert rl.poisson.var(1.9999) == sc.poisson.var(1.9999)

    def test_16(self):
        assert rl.poisson.var(2.0001) == sc.poisson.var(2.0001)

    def test_17(self):
        assert rl.poisson.var(1.999999) == sc.poisson.var(1.999999)

    def test_18(self):
        assert rl.poisson.var(2.000001) == sc.poisson.var(2.000001)

    def test_19(self):
        assert rl.poisson.var(1e9, -3) == sc.poisson.var(1e9, -3)

    def test_20(self):
        mus = [0.1, 1.0, 5.0, 20.0]
        locs = [0, 5, -3, 10]
        for mu, loc in zip(mus, locs):
            result = rl.poisson.var(mu, loc)
            expected = sc.poisson.var(mu, loc)
            assert result == expected

    def test_21(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            mu = rng.uniform(0.1, 50.0)
            loc = rng.randint(-20, 20)
            result = rl.poisson.var(mu, loc)
            expected = sc.poisson.var(mu, loc)
            assert result == expected

#-----------------------------------------------------------------------------#
# ---- POISSON.STD(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonStd:
    def test_01(self):
        assert rl.poisson.std(1.0) == sc.poisson.std(1.0)

    def test_02(self):
        assert rl.poisson.std(2.0) == sc.poisson.std(2.0)

    def test_03(self):
        assert rl.poisson.std(10.0) == sc.poisson.std(10.0)

    def test_04(self):
        assert rl.poisson.std(0.0) == sc.poisson.std(0.0)

    def test_05(self):
        assert rl.poisson.std(0.0001) == sc.poisson.std(0.0001)

    def test_06(self):
        assert rl.poisson.std(100.0) == sc.poisson.std(100.0)

    def test_07(self):
        assert rl.poisson.std(1e6) == sc.poisson.std(1e6)

    def test_08(self):
        assert rl.poisson.std(0.000001) == sc.poisson.std(0.000001)

    def test_09(self):
        assert rl.poisson.std(0.5) == sc.poisson.std(0.5)

    def test_10(self):
        with pytest.raises(Exception):
            rl.poisson.std(-1.0)

    def test_11(self):
        with pytest.raises(Exception):
            rl.poisson.std(float('inf'))

    def test_12(self):
        with pytest.raises(Exception):
            rl.poisson.std(float('nan'))

    def test_13(self):
        assert rl.poisson.std(1.5, 5) == sc.poisson.std(1.5, 5)

    def test_14(self):
        assert rl.poisson.std(9.9) == sc.poisson.std(9.9)

    def test_15(self):
        assert rl.poisson.std(1.9999) == sc.poisson.std(1.9999)

    def test_16(self):
        assert rl.poisson.std(2.0001) == sc.poisson.std(2.0001)

    def test_17(self):
        assert rl.poisson.std(1.999999) == sc.poisson.std(1.999999)

    def test_18(self):
        assert rl.poisson.std(2.000001) == sc.poisson.std(2.000001)

    def test_19(self):
        assert rl.poisson.std(1e9, -3) == sc.poisson.std(1e9, -3)

    def test_20(self):
        mus = [0.1, 1.0, 5.0, 20.0]
        locs = [0, 5, -3, 10]
        for mu, loc in zip(mus, locs):
            result = rl.poisson.std(mu, loc)
            expected = sc.poisson.std(mu, loc)
            assert result == expected

    def test_21(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            mu = rng.uniform(0.1, 50.0)
            loc = rng.randint(-20, 20)
            result = rl.poisson.std(mu, loc)
            expected = sc.poisson.std(mu, loc)
            assert result == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- POISSON.INTERVAL(confidence, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonInterval:
    def test_01(self):
        assert rl.poisson.interval(0.95, 5.0, 0) == sc.poisson.interval(0.95, 5.0, 0)

    def test_02(self):
        assert rl.poisson.interval(0.90, 2.0, 0) == sc.poisson.interval(0.90, 2.0, 0)

    def test_03(self):
        assert rl.poisson.interval(0.80, 2.0, 5) == sc.poisson.interval(0.80, 2.0, 5)

    def test_04(self):
        assert rl.poisson.interval(0.99, 0.1, 0) == sc.poisson.interval(0.99, 0.1, 0)

    def test_05(self):
        assert rl.poisson.interval(0.75, 3.5, 10) == sc.poisson.interval(0.75, 3.5, 10)

    def test_06(self):
        assert rl.poisson.interval(0.50, 10.0, 0) == sc.poisson.interval(0.50, 10.0, 0)

    def test_07(self):
        assert rl.poisson.interval(0.50, 10.0, 5) == sc.poisson.interval(0.50, 10.0, 5)

    def test_08(self):
        assert rl.poisson.interval(0.95, 100.0, 0) == sc.poisson.interval(0.95, 100.0, 0)

    def test_09(self):
        assert rl.poisson.interval(0.95, 100.0, -5) == sc.poisson.interval(0.95, 100.0, -5)

    def test_10(self):
        assert rl.poisson.interval(0.90, 50.0, 0) == sc.poisson.interval(0.90, 50.0, 0)

    def test_11(self):
        assert rl.poisson.interval(0.99, 20.0, 0) == sc.poisson.interval(0.99, 20.0, 0)

    def test_12(self):
        assert rl.poisson.interval(0.80, 15.0, 0) == sc.poisson.interval(0.80, 15.0, 0)

    def test_13(self):
        assert rl.poisson.interval(0.80, 15.0, 10) == sc.poisson.interval(0.80, 15.0, 10)

    def test_14(self):
        with pytest.raises(Exception):
            rl.poisson.interval(0.95, -1.0, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.poisson.interval(0.95, float("inf"), 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.poisson.interval(0.95, float("-inf"), 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.poisson.interval("abc", 5.0, 0)

    def test_18(self):
        with pytest.raises(Exception):
            rl.poisson.interval(0.95, "abc", 0)

    def test_19(self):
        mus = [0.1, 1.0, 5.0, 20.0]
        locs = [0, 5, -3, 10]
        for mu, loc in zip(mus, locs):
            result = rl.poisson.interval(0.90, mu, loc)
            expected = sc.poisson.interval(0.90, mu, loc)
            assert result == expected

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            confidence = rng.uniform(0.01, 0.99)
            mu = rng.uniform(0.1, 50.0)
            loc = rng.randint(-20, 20)
            result = rl.poisson.interval(confidence, mu, loc)
            expected = sc.poisson.interval(confidence, mu, loc)
            assert result == expected
