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

#-----------------------------------------------------------------------------#
# ---- RANDINT.RVS(low, high, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestRandintRVS:
    def test_01(self):
        out = rl.randint.rvs(1, 6, 0, 3, 123)
        assert len(out) == 3
        assert all(1 <= x <= 6 for x in out)

    def test_02(self):
        out1 = rl.randint.rvs(10, 20, 0, 5, 999)
        out2 = rl.randint.rvs(10, 20, 0, 5, 999)
        assert np.array_equal(out1, out2)

    def test_03(self):
        out = rl.randint.rvs(0, 10, 5, 100, 42)
        assert all(5 <= x <= 15 for x in out)

    def test_04(self):
        out = rl.randint.rvs(5, 5, 0, 10, 123)
        assert np.array_equal(out, np.array([5] * 10))

    def test_05(self):
        out = rl.randint.rvs(5, 5, 10, 10, 123)
        assert np.array_equal(out, np.array([15] * 10))

    def test_06(self):
        out = rl.randint.rvs(0, 0, 0, 10, 123)
        assert np.array_equal(out, np.array([0] * 10))

    def test_07(self):
        low, high = 0, 100
        samples = np.array(rl.randint.rvs(low, high, 0, 100000, 123))
        expected_mean = (low + high) / 2
        assert samples.mean() == pytest.approx(expected_mean, abs=1e-2, rel=1e-2)

    def test_08(self):
        low, high = 0, 100
        samples = np.array(rl.randint.rvs(low, high, 0, 100000, 123))
        expected_var = ((high - low + 1)**2 - 1) / 12
        assert samples.var() == pytest.approx(expected_var, abs=1e-2, rel=1e-2)

    def test_09(self):
        out = rl.randint.rvs(-10, 10, 0, 5000, 123)
        assert all(x >= -10 for x in out)

    def test_10(self):
        out = rl.randint.rvs(-10, 10, 0, 5000, 123)
        assert all(x <= 10 for x in out)

    def test_11(self):
        out = rl.randint.rvs(0, 10, 10, 5000, 123)
        assert all(10 <= x <= 20 for x in out)

    def test_12(self):
        low, high = -5, 5
        out = rl.randint.rvs(low, high, 0, 2000, 123)
        assert all(low <= x <= high for x in out)

    def test_13(self):
        low, high = 100, 200
        out = rl.randint.rvs(low, high, 0, 2000, 123)
        assert all(low <= x <= high for x in out)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.rvs(10, 5, 0, 5)

    def test_15(self):
        with pytest.raises(Exception):
            rl.randint.rvs(0, 10, 0, -5)

    def test_16(self):
        with pytest.raises(Exception):
            rl.randint.rvs(0, 10, "abc", 5)

    def test_17(self):
        with pytest.raises(Exception):
            rl.randint.rvs("a", 10, 0, 5)

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.rvs(0, "b", 0, 5)

#-----------------------------------------------------------------------------#
# ---- RANDINT.PMF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintPMF:
    def test_01(self):
        assert rl.randint.pmf(3, 0, 5) == sc.randint.pmf(3, 0, 6)

    def test_02(self):
        assert rl.randint.pmf(0, 0, 5) == sc.randint.pmf(0, 0, 6)

    def test_03(self):
        assert rl.randint.pmf(5, 0, 5) == sc.randint.pmf(5, 0, 6)

    def test_04(self):
        assert rl.randint.pmf(-1, 0, 5) == sc.randint.pmf(-1, 0, 6)

    def test_05(self):
        assert rl.randint.pmf(6, 0, 5) == sc.randint.pmf(6, 0, 6)

    def test_06(self):
        assert rl.randint.pmf(10, 10, 10) == sc.randint.pmf(10, 10, 11)

    def test_07(self):
        assert rl.randint.pmf(50, 0, 100) == sc.randint.pmf(50, 0, 101)

    def test_08(self):
        assert rl.randint.pmf(-3, -10, -1) == sc.randint.pmf(-3, -10, 0)

    def test_09(self):
        # Large values
        assert rl.randint.pmf(1000000, 0, 2000000) == sc.randint.pmf(1000000, 0, 2000001)

    def test_10(self):
        assert rl.randint.pmf(7, 0, 5, loc=2) == sc.randint.pmf(7 - 2, 0, 6)

    def test_11(self):
        assert rl.randint.pmf(2, 0, 5, loc=2) == sc.randint.pmf(2 - 2, 0, 6)

    def test_12(self):
        assert rl.randint.pmf(20, 0, 5, loc=10) == sc.randint.pmf(20 - 10, 0, 6)

    def test_13(self):
        low = 10
        high = 30
        ks = np.random.RandomState(123).randint(low - 5, high + 6, 200)
        outs = np.array([rl.randint.pmf(int(k), low, high, 0) for k in ks])
        refs = sc.randint.pmf(ks, low, high + 1)
        assert np.all(outs == refs)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.pmf(5, 10, 0)

    def test_15(self):
        low, high = 0, 10
        vals = [rl.randint.pmf(k, low, high) for k in range(low, high + 1)]
        assert len(set(vals)) == 1

    def test_16(self):
        low, high = 3, 8
        total = sum(rl.randint.pmf(k, low, high) for k in range(low, high + 1))
        assert total == 1.0

#-----------------------------------------------------------------------------#
# ---- RANDINT.CDF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintCDF:
    def test_01(self):
        assert rl.randint.cdf(0, 0, 4) == sc.randint.cdf(0, 0, 5)

    def test_02(self):
        assert rl.randint.cdf(2, 0, 4) == sc.randint.cdf(2, 0, 5)

    def test_03(self):
        assert rl.randint.cdf(4, 0, 4) == sc.randint.cdf(4, 0, 5)

    def test_04(self):
        assert rl.randint.cdf(10, 3, 7) == sc.randint.cdf(10, 3, 8)

    def test_05(self):
        assert rl.randint.cdf(-5, 0, 4) == sc.randint.cdf(-5, 0, 5)

    def test_06(self):
        assert rl.randint.cdf(100, 100, 100) == sc.randint.cdf(100, 100, 101)

    def test_07(self):
        assert rl.randint.cdf(101, 100, 100) == sc.randint.cdf(101, 100, 101)

    def test_08(self):
        assert rl.randint.cdf(50, -10, 10) == sc.randint.cdf(50, -10, 11)

    def test_09(self):
        assert rl.randint.cdf(-1, 5, 5) == sc.randint.cdf(-1, 5, 6)

    def test_10(self):
        assert rl.randint.cdf(5, 5, 5) == sc.randint.cdf(5, 5, 6)

    def test_11(self):
        assert rl.randint.cdf(10, 0, 1_000_000) == sc.randint.cdf(10, 0, 1_000_001)

    def test_12(self):
        assert rl.randint.cdf(999_999, 0, 1_000_000) == sc.randint.cdf(999_999, 0, 1_000_001)

    def test_13(self):
        low, high = 0, 200
        ks = np.random.RandomState(101).randint(-50, 300, 200)
        outs = np.array([rl.randint.cdf(int(k), low, high) for k in ks])
        refs = sc.randint.cdf(ks, low, high + 1)
        assert np.all(outs == refs)

    def test_14(self):
        assert rl.randint.cdf(5, 0, 4, loc=2) == sc.randint.cdf(5 - 2, 0, 5)

    def test_15(self):
        assert rl.randint.cdf(20, 10, 20, loc=5) == sc.randint.cdf(20 - 5, 10, 21)

    def test_16(self):
        assert rl.randint.cdf(170, 100, 300, loc=100) == sc.randint.cdf(170 - 100, 100, 301)

    def test_17(self):
        with pytest.raises(Exception):
            rl.randint.cdf(5, 10, 9)

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.cdf(5, 0, 4, loc="bad")

    def test_19(self):
        with pytest.raises(Exception):
            rl.randint.cdf("x", 0, 4)

#-----------------------------------------------------------------------------#
# ---- RANDINT.SF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintSF:
    def test_01(self):
        assert rl.randint.sf(-1, 0, 4) == sc.randint.sf(-1, 0, 5)

    def test_02(self):
        assert rl.randint.sf(0, 0, 4) == sc.randint.sf(0, 0, 5)

    def test_03(self):
        assert rl.randint.sf(1, 0, 4) == sc.randint.sf(1, 0, 5)

    def test_04(self):
        assert rl.randint.sf(4, 0, 4) == sc.randint.sf(4, 0, 5)

    def test_05(self):
        assert rl.randint.sf(5, 0, 4) == sc.randint.sf(5, 0, 5)

    def test_06(self):
        assert rl.randint.sf(3, -2, 2) == sc.randint.sf(3, -2, 3)

    def test_07(self):
        assert rl.randint.sf(0, -5, 5) == pytest.approx(sc.randint.sf(0, -5, 6), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.randint.sf(10, 5, 15) == pytest.approx(sc.randint.sf(10, 5, 16), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        assert rl.randint.sf(-100, 0, 10) == sc.randint.sf(-100, 0, 11)

    def test_10(self):
        assert rl.randint.sf(10, 10, 10) == sc.randint.sf(10, 10, 11)

    def test_11(self):
        assert rl.randint.sf(11, 10, 10) == sc.randint.sf(11, 10, 11)

    def test_12(self):
        assert rl.randint.sf(500, 0, 1000) == pytest.approx(sc.randint.sf(500, 0, 1001), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        assert rl.randint.sf(999, 0, 1000) == pytest.approx(sc.randint.sf(999, 0, 1001), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.randint.sf(5, 0, 4, loc=2) == pytest.approx(sc.randint.sf(5, 0, 5, 2), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        assert rl.randint.sf(100, 50, 150, loc=20) == sc.randint.sf(100, 50, 151, 20)

    def test_16(self):
        assert rl.randint.sf(200, 100, 300, loc=50) == pytest.approx(sc.randint.sf(200 - 50, 100, 301), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        low, high = 10, 50
        ks = np.random.RandomState(123).randint(low - 10, high + 10, 200)
        outs = np.array([rl.randint.sf(int(k), low, high, 0) for k in ks])
        refs = sc.randint.sf(ks, low, high + 1)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.sf(5, 10, 9)

    def test_19(self):
        with pytest.raises(Exception):
            rl.randint.sf(0, 0, 10, loc="bad")

    def test_20(self):
        with pytest.raises(Exception):
            rl.randint.sf(0, "a", 10)

#-----------------------------------------------------------------------------#
# ---- RANDINT.PPF(q, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintPPF:
    def test_01(self):
        assert rl.randint.ppf(0.0, 1, 6, 0) == sc.randint.ppf(0.0, 1, 6) + 1 # Due to SciPy's behaviour

    def test_02(self):
        assert rl.randint.ppf(1.0, 1, 6, 0) == sc.randint.ppf(1.0, 1, 7)

    def test_03(self):
        assert rl.randint.ppf(0.5, 1, 6, 0) == sc.randint.ppf(0.5, 1, 7)

    def test_04(self):
        assert rl.randint.ppf(0.25, 1, 6, 2) == sc.randint.ppf(0.25, 1, 7, 2)

    def test_05(self):
        assert rl.randint.ppf(0.75, 1, 6, -3) == sc.randint.ppf(0.75, 1, 7, -3)

    def test_06(self):
        assert rl.randint.ppf(0.0, -5, 5, 0) == -5

    def test_07(self):
        assert rl.randint.ppf(1.0, -5, 5, 0) == 5

    def test_08(self):
        assert rl.randint.ppf(0.999999999, 10, 20, 0) == sc.randint.ppf(0.999999999, 10, 21)

    def test_09(self):
        assert rl.randint.ppf(0.000000001, 10, 20, 0) == sc.randint.ppf(0.000000001, 10, 21)

    def test_10(self):
        assert rl.randint.ppf(0.5, 0, 10, 10) == sc.randint.ppf(0.5, 0, 11, 10)

    def test_11(self):
        assert rl.randint.ppf(0.5, -10, -1, 5) == sc.randint.ppf(0.5, -10, 0, 5)

    def test_12(self):
        with pytest.raises(Exception):
            rl.randint.ppf(-0.1, 0, 10, 0)

    def test_13(self):
        with pytest.raises(Exception):
            rl.randint.ppf(1.1, 0, 10, 0)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.ppf(0.5, 10, 0, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.randint.ppf(0.5, 0, 10, "abc")

    def test_16(self):
        qs = np.linspace(0, 1, 101)[1:] # Skip q = 0 due to SciPy's behaviour
        low = 3
        high = 15
        outs = np.array([rl.randint.ppf(q, low, high, 0) for q in qs])
        refs = sc.randint.ppf(qs, low, high + 1)
        assert np.all(outs == refs)

    def test_17(self):
        low = -20
        high = 50
        qs = np.random.RandomState(123).rand(500)
        outs = np.array([rl.randint.ppf(float(q), low, high, 0) for q in qs])
        refs = sc.randint.ppf(qs, low, high + 1)
        assert np.all(outs == refs)

#-----------------------------------------------------------------------------#
# ---- RANDINT.MEDIAN(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintMedian:
    def test_01(self):
        assert rl.randint.median(0, 4, 0) == sc.randint.median(0, 5, 0)

    def test_02(self):
        assert rl.randint.median(0, 3, 0) == sc.randint.median(0, 4, 0)

    def test_03(self):
        assert rl.randint.median(0, 4, 5) == sc.randint.median(0, 5, 5)

    def test_04(self):
        assert rl.randint.median(0, 3, 10) == sc.randint.median(0, 4, 10)

    def test_05(self):
        assert rl.randint.median(-5, 5, 0) == sc.randint.median(-5, 6, 0)

    def test_06(self):
        assert rl.randint.median(7, 7, 0) == sc.randint.median(7, 8, 0)

    def test_07(self):
        assert rl.randint.median(7, 7, 3) == sc.randint.median(7, 8, 3)

    def test_08(self):
        assert rl.randint.median(-100, 100, 0) == sc.randint.median(-100, 101, 0)

    def test_09(self):
        assert rl.randint.median(10, 20, 0) == sc.randint.median(10, 21, 0)

    def test_10(self):
        assert rl.randint.median(10, 20, 5) == sc.randint.median(10, 21, 5)

    def test_11(self):
        assert rl.randint.median(1, 2, 0) == sc.randint.median(1, 3, 0)

    def test_12(self):
        assert rl.randint.median(1, 2, 10) == sc.randint.median(1, 3, 10)

    def test_13(self):
        assert rl.randint.median(10, 20, -5) == sc.randint.median(10, 21, -5)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.median(5, 3, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.randint.median(1.5, 3, 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.randint.median(1, "abc", 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.randint.median(1, 3, "xyz")

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.median(0, float("inf"), 0)

    def test_19(self):
        lows = [-5, 0, 3]
        highs = [5, 10, 20]
        locs = [-2, 0, 3]
        for low in lows:
            for high in highs:
                if low <= high:
                    for loc in locs:
                        expected = sc.randint.median(low, high + 1, loc)
                        assert rl.randint.median(low, high, loc) == expected

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            low = rng.randint(-1000, 1000)
            high = rng.randint(low, low + 1000)
            loc = rng.randint(-50, 50)
            expected = sc.randint.median(low, high + 1, loc)
            assert rl.randint.median(low, high, loc) == expected

#-----------------------------------------------------------------------------#
# ---- RANDINT.MEAN(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintMean:
    def test_01(self):
        assert rl.randint.mean(0, 2, 0) == sc.randint.mean(0, 3, 0)

    def test_02(self):
        assert rl.randint.mean(2, 4, 0) == sc.randint.mean(2, 5, 0)

    def test_03(self):
        assert rl.randint.mean(2, 4, 5) == sc.randint.mean(2, 5, 5)

    def test_04(self):
        assert rl.randint.mean(-5, 5, 0) == sc.randint.mean(-5, 6, 0)

    def test_05(self):
        assert rl.randint.mean(-5, 5, 10) == sc.randint.mean(-5, 6, 10)

    def test_06(self):
        assert rl.randint.mean(10, 11, 0) == sc.randint.mean(10, 12, 0)

    def test_07(self):
        assert rl.randint.mean(10, 11, 5) == sc.randint.mean(10, 12, 5)

    def test_08(self):
        assert rl.randint.mean(-10, -5, 0) == sc.randint.mean(-10, -4, 0)

    def test_09(self):
        assert rl.randint.mean(-10, -5, 5) == sc.randint.mean(-10, -4, 5)

    def test_10(self):
        assert rl.randint.mean(0, 10, 0) == sc.randint.mean(0, 11)

    def test_11(self):
        assert rl.randint.mean(5, 15, 0) == sc.randint.mean(5, 16)

    def test_12(self):
        assert rl.randint.mean(100, 200, 0) == sc.randint.mean(100, 201)

    def test_13(self):
        assert rl.randint.mean(5, 7, 10) == sc.randint.mean(5, 8, 10)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.mean(10, 5, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.randint.mean(0, 10, float("inf"))

    def test_16(self):
        with pytest.raises(Exception):
            rl.randint.mean(0, 10, float("nan"))

    def test_17(self):
        with pytest.raises(Exception):
            rl.randint.mean(0, 10, "abc")

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.mean("abc", 10, 0)

    def test_19(self):
        lows = [-10, 0, 5, 20]
        highs = [0, 10, 20, 50]
        for low, high in zip(lows, highs):
            assert rl.randint.mean(low, high) == sc.randint.mean(low, high+1)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            low = rng.randint(-100, 100)
            high = rng.randint(low + 1, low + 201)
            loc = rng.randint(-20, 20)
            assert rl.randint.mean(low, high, loc) == sc.randint.mean(low, high + 1, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.VAR(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintVar:
    def test_01(self):
        assert rl.randint.var(0, 1, 0) == sc.randint.var(0, 2, 0)

    def test_02(self):
        assert rl.randint.var(2, 4, 0) == sc.randint.var(2, 5, 0)

    def test_03(self):
        assert rl.randint.var(2, 4, 5) == sc.randint.var(2, 5, 5)

    def test_04(self):
        assert rl.randint.var(-3, 3, 0) == sc.randint.var(-3, 4, 0)

    def test_05(self):
        assert rl.randint.var(-3, 4, 10) == sc.randint.var(-3, 5, 10)

    def test_06(self):
        assert rl.randint.var(10, 11, 0) == sc.randint.var(10, 12, 0)

    def test_07(self):
        assert rl.randint.var(10, 11, 5) == sc.randint.var(10, 12, 5)

    def test_08(self):
        assert rl.randint.var(100, 200, 0) == sc.randint.var(100, 201, 0)

    def test_09(self):
        assert rl.randint.var(100, 200, -5) == sc.randint.var(100, 201, -5)

    def test_10(self):
        assert rl.randint.var(-50, 50, 0) == sc.randint.var(-50, 51)

    def test_11(self):
        assert rl.randint.var(-100, 100, 0) == sc.randint.var(-100, 101)

    def test_12(self):
        assert rl.randint.var(5, 15, 0) == sc.randint.var(5, 16)

    def test_13(self):
        assert rl.randint.var(5, 15, 10) == sc.randint.var(5, 16)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.var(5, 4, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.randint.var(0, float("inf"), 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.randint.var(float("-inf"), 10, 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.randint.var(0, 10, "abc")

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.var("abc", 10, 0)

    def test_19(self):
        lows = [-10, 0, 5, 20]
        highs = [0, 10, 20, 50]
        for low, high in zip(lows, highs):
            assert rl.randint.var(low, high) == sc.randint.var(low, high+1)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            low = rng.randint(-100, 100)
            high = rng.randint(low + 1, low + 201)
            loc = rng.randint(-20, 20)
            assert rl.randint.var(low, high, loc) == sc.randint.var(low, high + 1, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.STD(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintStd:
    def test_01(self):
        assert rl.randint.std(0, 1, 0) == sc.randint.std(0, 2, 0)

    def test_02(self):
        assert rl.randint.std(2, 4, 0) == sc.randint.std(2, 5, 0)

    def test_03(self):
        assert rl.randint.std(2, 4, 5) == sc.randint.std(2, 5, 5)

    def test_04(self):
        assert rl.randint.std(-3, 3, 0) == sc.randint.std(-3, 4, 0)

    def test_05(self):
        assert rl.randint.std(-3, 4, 10) == sc.randint.std(-3, 5, 10)

    def test_06(self):
        assert rl.randint.std(10, 11, 0) == sc.randint.std(10, 12, 0)

    def test_07(self):
        assert rl.randint.std(10, 11, 5) == sc.randint.std(10, 12, 5)

    def test_08(self):
        assert rl.randint.std(100, 200, 0) == sc.randint.std(100, 201, 0)

    def test_09(self):
        assert rl.randint.std(100, 200, -5) == sc.randint.std(100, 201, -5)

    def test_10(self):
        assert rl.randint.std(-50, 50, 0) == sc.randint.std(-50, 51)

    def test_11(self):
        assert rl.randint.std(-100, 100, 0) == sc.randint.std(-100, 101)

    def test_12(self):
        assert rl.randint.std(5, 15, 0) == sc.randint.std(5, 16)

    def test_13(self):
        assert rl.randint.std(5, 15, 10) == sc.randint.std(5, 16)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.std(5, 4, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.randint.std(0, float("inf"), 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.randint.std(float("-inf"), 10, 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.randint.std(0, 10, "abc")

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.std("abc", 10, 0)

    def test_19(self):
        lows = [-10, 0, 5, 20]
        highs = [0, 10, 20, 50]
        for low, high in zip(lows, highs):
            assert rl.randint.std(low, high) == sc.randint.std(low, high + 1)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            low = rng.randint(-100, 100)
            high = rng.randint(low + 1, low + 201)
            loc = rng.randint(-20, 20)
            assert rl.randint.std(low, high, loc) == sc.randint.std(low, high + 1, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.INTERVAL(confidence, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintInterval:
    def test_01(self):
        assert rl.randint.interval(0.95, 0, 1, 0) == sc.randint.interval(0.95, 0, 2, 0)

    def test_02(self):
        assert rl.randint.interval(0.90, 2, 4, 0) == sc.randint.interval(0.90, 2, 5, 0)

    def test_03(self):
        assert rl.randint.interval(0.80, 2, 4, 5) == sc.randint.interval(0.80, 2, 5, 5)

    def test_04(self):
        assert rl.randint.interval(0.99, -3, 3, 0) == sc.randint.interval(0.99, -3, 4, 0)

    def test_05(self):
        assert rl.randint.interval(0.75, -3, 4, 10) == sc.randint.interval(0.75, -3, 5, 10)

    def test_06(self):
        assert rl.randint.interval(0.50, 10, 11, 0) == sc.randint.interval(0.50, 10, 12, 0)

    def test_07(self):
        assert rl.randint.interval(0.50, 10, 11, 5) == sc.randint.interval(0.50, 10, 12, 5)

    def test_08(self):
        assert rl.randint.interval(0.95, 100, 200, 0) == sc.randint.interval(0.95, 100, 201, 0)

    def test_09(self):
        assert rl.randint.interval(0.95, 100, 200, -5) == sc.randint.interval(0.95, 100, 201, -5)

    def test_10(self):
        assert rl.randint.interval(0.90, -50, 50, 0) == sc.randint.interval(0.90, -50, 51, 0)

    def test_11(self):
        assert rl.randint.interval(0.99, -100, 100, 0) == sc.randint.interval(0.99, -100, 101, 0)

    def test_12(self):
        assert rl.randint.interval(0.80, 5, 15, 0) == sc.randint.interval(0.80, 5, 16, 0)

    def test_13(self):
        assert rl.randint.interval(0.80, 5, 15, 10) == sc.randint.interval(0.80, 5, 16, 10)

    def test_14(self):
        with pytest.raises(Exception):
            rl.randint.interval(0.95, 5, 4, 0)

    def test_15(self):
        with pytest.raises(Exception):
            rl.randint.interval(0.95, 0, float("inf"), 0)

    def test_16(self):
        with pytest.raises(Exception):
            rl.randint.interval(0.95, float("-inf"), 10, 0)

    def test_17(self):
        with pytest.raises(Exception):
            rl.randint.interval("abc", 0, 10, 0)

    def test_18(self):
        with pytest.raises(Exception):
            rl.randint.interval(0.95, "abc", 10, 0)

    def test_19(self):
        lows = [-10, 0, 5, 20]
        highs = [0, 10, 20, 50]
        for low, high in zip(lows, highs):
            assert rl.randint.interval(0.90, low, high) == sc.randint.interval(0.90, low, high + 1)

    def test_20(self):
        rng = np.random.RandomState(123)
        for _ in range(200):
            confidence = rng.uniform(0.01, 0.99)
            low = rng.randint(-100, 100)
            high = rng.randint(low + 1, low + 201)
            loc = rng.randint(-20, 20)
            assert rl.randint.interval(confidence, low, high, loc) == sc.randint.interval(confidence, low, high + 1, loc)
