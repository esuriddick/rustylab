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

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.RVS(p, loc, size, random_state)
# --------------------------------------------------------------------------- #
class TestBernoulliRVS:
    def test_01(self):
        out = rl.bernoulli.rvs(0.3, 0, 5, 123)
        assert len(out) == 5
        assert all(x in (0, 1) for x in out)

    def test_02(self):
        out1 = rl.bernoulli.rvs(0.7, 0, 10, 999)
        out2 = rl.bernoulli.rvs(0.7, 0, 10, 999)
        assert out1 == out2

    def test_03(self):
        out = rl.bernoulli.rvs(0.5, 5, 20, 42)
        assert all(x in (5, 6) for x in out)

    def test_04(self):
        out = rl.bernoulli.rvs(0.0, 0, 10, 123)
        assert out == [0] * 10

    def test_05(self):
        out = rl.bernoulli.rvs(1.0, 0, 10, 123)
        assert out == [1] * 10

    def test_06(self):
        p = 0.3
        samples = np.array(rl.bernoulli.rvs(p, 0, 100000, 123))
        assert samples.mean() == pytest.approx(p, abs = 1e-2, rel=1e-2)

    def test_07(self):
        p = 0.3
        samples = np.array(rl.bernoulli.rvs(p, 0, 100000, 123))
        assert samples.var() == pytest.approx(p * (1 - p), abs = 1e-2, rel=1e-2)

    def test_08(self):
        with pytest.raises(Exception):
            rl.bernoulli.rvs(-0.1, 0, 5)

    def test_09(self):
        with pytest.raises(Exception):
            rl.bernoulli.rvs(1.1, 0, 5)

    def test_10(self):
        with pytest.raises(Exception):
            rl.bernoulli.rvs(0.5, 0, -5)

    def test_11(self):
        with pytest.raises(Exception):
            rl.bernoulli.rvs(0.5, "abc", 5)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.PMF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliPMF:
    def test_01(self):
        assert rl.bernoulli.pmf(0, 0.5) == pytest.approx(sc.bernoulli.pmf(0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        assert rl.bernoulli.pmf(1, 0.5) == sc.bernoulli.pmf(1, 0.5)

    def test_03(self):
        assert rl.bernoulli.pmf(5, 0.3, loc = 5) == pytest.approx(sc.bernoulli.pmf(5, 0.3, 5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.pmf(0, -0.1)

    def test_05(self):
        with pytest.raises(Exception):
            rl.bernoulli.pmf(0, 1.1)

    def test_06(self):
        rng = np.random.default_rng(456)
        for _ in range(50):
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            k = rng.integers(loc - 2, loc + 3)
            assert rl.bernoulli.pmf(k, p, loc) == pytest.approx(sc.bernoulli.pmf(k, p, loc), abs=abs_thresh, rel=rel_thresh)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.CDF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliCDF:
    def test_01(self):
        assert rl.bernoulli.cdf(0, 0.5) == sc.bernoulli.cdf(0, 0.5)

    def test_02(self):
        assert rl.bernoulli.cdf(1, 0.5) == sc.bernoulli.cdf(1, 0.5)

    def test_03(self):
        assert rl.bernoulli.cdf(5, 0.3, loc = 5) == sc.bernoulli.cdf(5, 0.3, 5)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.cdf(0, -0.1)

    def test_05(self):
        with pytest.raises(Exception):
            rl.bernoulli.cdf(0, 1.1)

    def test_06(self):
        rng = np.random.default_rng(789)
        for _ in range(50):
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            k = rng.integers(loc - 2, loc + 3)
            assert rl.bernoulli.cdf(k, p, loc) == pytest.approx(sc.bernoulli.cdf(k, p, loc), abs=abs_thresh, rel=rel_thresh)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.SF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliSF:
    def test_01(self):
        assert rl.bernoulli.sf(0, 0.5) == sc.bernoulli.sf(0, 0.5)

    def test_02(self):
        assert rl.bernoulli.sf(1, 0.5) == sc.bernoulli.sf(1, 0.5)

    def test_03(self):
        assert rl.bernoulli.sf(5, 0.3, loc = 5) == sc.bernoulli.sf(5, 0.3, 5)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.sf(0, -0.1)

    def test_05(self):
        with pytest.raises(Exception):
            rl.bernoulli.sf(0, 1.1)

    def test_06(self):
        rng = np.random.default_rng(987)
        for _ in range(50):
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            k = rng.integers(loc - 2, loc + 3)
            assert rl.bernoulli.sf(k, p, loc) == pytest.approx(sc.bernoulli.sf(k, p, loc), abs=abs_thresh, rel=rel_thresh)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.PPF(q, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliPPF:
    def test_01(self):
        assert rl.bernoulli.ppf(0.25, 0.5) == sc.bernoulli.ppf(0.25, 0.5)

    def test_02(self):
        assert rl.bernoulli.ppf(0.75, 0.5) == sc.bernoulli.ppf(0.75, 0.5)

    def test_03(self):
        assert rl.bernoulli.ppf(0.75, 0.5, 5) == sc.bernoulli.ppf(0.75, 0.5, 5)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.ppf(-0.1, 0.5)

    def test_05(self):
        with pytest.raises(Exception):
            rl.bernoulli.ppf(1.1, 0.5)

    def test_06(self):
        with pytest.raises(Exception):
            rl.bernoulli.ppf(0.5, -0.1)

    def test_07(self):
        with pytest.raises(Exception):
            rl.bernoulli.ppf(0.5, 0.5, "abc")

    def test_08(self):
        rng = np.random.default_rng(654)
        for _ in range(50):
            q = rng.uniform(0, 1)
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            assert rl.bernoulli.ppf(q, p, loc) == sc.bernoulli.ppf(q, p, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.MEDIAN(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliMedian:
    def test_01(self):
        assert rl.bernoulli.median(0.3) == sc.bernoulli.median(0.3)

    def test_02(self):
        assert rl.bernoulli.median(0.3, 5) == sc.bernoulli.median(0.3, 5)

    def test_03(self):
        with pytest.raises(Exception):
            rl.bernoulli.median(-0.1)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.median(0.5, "abc")

    def test_05(self):
        rng = np.random.default_rng(999)
        for _ in range(50):
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            assert rl.bernoulli.median(p, loc) == sc.bernoulli.median(p, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.MEAN(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliMean:
    def test_01(self):
        assert rl.bernoulli.mean(0.3) == sc.bernoulli.mean(0.3)

    def test_02(self):
        assert rl.bernoulli.mean(0.3, 5) == sc.bernoulli.mean(0.3, 5)

    def test_03(self):
        with pytest.raises(Exception):
            rl.bernoulli.mean(-0.1)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.mean(0.5, "abc")

    def test_05(self):
        rng = np.random.default_rng(321)
        for _ in range(50):
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            assert rl.bernoulli.mean(p, loc) == pytest.approx(sc.bernoulli.mean(p, loc), abs=abs_thresh, rel=rel_thresh)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.VAR(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliVar:
    def test_01(self):
        assert rl.bernoulli.var(0.3) == sc.bernoulli.var(0.3)

    def test_02(self):
        assert rl.bernoulli.var(0.3, 5) == sc.bernoulli.var(0.3, 5)

    def test_03(self):
        with pytest.raises(Exception):
            rl.bernoulli.var(-0.1)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.var(0.5, "abc")

    def test_05(self):
        rng = np.random.default_rng(222)
        for _ in range(50):
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            assert rl.bernoulli.var(p, loc) == pytest.approx(sc.bernoulli.var(p, loc), abs=abs_thresh, rel=rel_thresh)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.STD(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliStd:
    def test_01(self):
        assert rl.bernoulli.std(0.3) == sc.bernoulli.std(0.3)

    def test_02(self):
        assert rl.bernoulli.std(0.3, 5) == sc.bernoulli.std(0.3, 5)

    def test_03(self):
        with pytest.raises(Exception):
            rl.bernoulli.std(-0.1)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.std(0.5, "abc")

    def test_05(self):
        rng = np.random.default_rng(111)
        for _ in range(50):
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            assert rl.bernoulli.std(p, loc) == pytest.approx(sc.bernoulli.std(p, loc), abs=abs_thresh, rel=rel_thresh)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.INTERVAL(confidence, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliInterval:
    def test_01(self):
        assert rl.bernoulli.interval(0.95, 0.3) == sc.bernoulli.interval(0.95, 0.3)

    def test_02(self):
        assert rl.bernoulli.interval(0.95, 0.3, 5) == sc.bernoulli.interval(0.95, 0.3, 5)

    def test_03(self):
        with pytest.raises(Exception):
            rl.bernoulli.interval(-0.1, 0.5)

    def test_04(self):
        with pytest.raises(Exception):
            rl.bernoulli.interval(1.1, 0.5)

    def test_05(self):
        with pytest.raises(Exception):
            rl.bernoulli.interval(0.95, -0.1)

    def test_06(self):
        with pytest.raises(Exception):
            rl.bernoulli.interval(0.95, 0.5, "abc")

    def test_07(self):
        rng = np.random.default_rng(888)
        for _ in range(50):
            conf = rng.uniform(0.01, 0.99)
            p = rng.uniform(0, 1)
            loc = rng.integers(-5, 5)
            assert rl.bernoulli.interval(conf, p, loc) == sc.bernoulli.interval(conf, p, loc)
