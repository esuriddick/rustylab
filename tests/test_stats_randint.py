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
# ---- EXAMPLES
# --------------------------------------------------------------------------- #
class TestRandintExamples:
    def test_rvs(self):
        assert rl.randint.rvs(1, 6, 0, 5, 123).to_list() == [3, 3, 2, 1, 5]
        assert rl.randint.rvs(10, 10, 5, 3).to_list() == [15, 15, 15]
        assert rl.randint.rvs(-3, 0, -2, 4, 101).to_list() == [-2, -5, -3, -2]

    def test_pmf(self):
        assert rl.randint.pmf(3, 1, 5, 0) == 0.2
        assert rl.randint.pmf(10, 10, 10, 0) == 1.0
        assert rl.randint.pmf(7, 0, 4, 3) == 0.2
 
    def test_cdf(self):
        assert rl.randint.cdf(2, 0, 4) == 0.6
        assert rl.randint.cdf(-5, 0, 4) == 0.0
        assert rl.randint.cdf(10, 3, 7, loc = 5) == 0.6
 
    def test_sf(self):
        assert rl.randint.sf(-1, 0, 4) == 1.0
        assert rl.randint.sf(1, 0, 4) == 0.6
        assert rl.randint.sf(4, 0, 4) == 0.0
 
    def test_ppf(self):
        assert rl.randint.ppf(0.0, 1, 6) == 1
        assert rl.randint.ppf(0.5, 1, 6) == 3
        assert rl.randint.ppf(0.9, 1, 6, loc = 10) == 16

    def test_isf(self):
        assert rl.randint.isf(0.3, 2, 9) == 7
        assert rl.randint.isf(0.5, 0, 100) == 50
        assert rl.randint.isf(0.0, 2, 9) == 9
 
    def test_median(self):
        assert rl.randint.median(0, 4) == 2
        assert rl.randint.median(0, 3) == 1
        assert rl.randint.median(10, 20, loc = 5) == 20
 
    def test_mean(self):
        assert rl.randint.mean(0, 0) == 0.0
        assert rl.randint.mean(2, 4) == 3.0
        assert rl.randint.mean(2, 4, loc = 10) == 13.0
 
    def test_var(self):
        assert rl.randint.var(0, 0) == 0.0
        assert rl.randint.var(2, 4) == 0.6666666666666666
        assert rl.randint.var(2, 4, loc = 10) == 0.6666666666666666
 
    def test_std(self):
        assert rl.randint.std(0, 0) == 0.0
        assert rl.randint.std(2, 4) == 0.816496580927726
        assert rl.randint.std(2, 4, loc = 10) == 0.816496580927726
 
    def test_interval(self):
        assert rl.randint.interval(0.95, 0, 10) == (0, 10)
        assert rl.randint.interval(0.90, 2, 6) == (2, 6)
        assert rl.randint.interval(0.80, 0, 3, 5) == (5, 8)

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
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(low, 10, 0, 5)
 
    def test_15(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, high, 0, 5)
 
    def test_16(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, 10, loc, 5)
 
    def test_17(self):
        for size in [0, -1, -5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, 10, 0, size)
 
    def test_18(self):
        for random_state in [-1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.rvs(0, 10, 0, 5, random_state)

#-----------------------------------------------------------------------------#
# ---- RANDINT.PMF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintPMF:
    def test_01(self):
        ks   = np.array([ 3,   0,   5,  -1,   6,  10,  50,  -3, 1000000,   7,   2,  20])
        lows = np.array([ 0,   0,   0,   0,   0,  10,   0, -10,       0,   0,   0,   0])
        highs= np.array([ 5,   5,   5,   5,   5,  10, 100,  -1, 2000000,   5,   5,   5])
        locs = np.array([ 0,   0,   0,   0,   0,   0,   0,   0,       0,   2,   2,  10])
        outs = np.array([rl.randint.pmf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.pmf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-500, 500, 1000)
        highs= lows + rng.randint(0, 200, 1000)
        locs = rng.randint(-100, 100, 1000)
        ks   = np.array([rng.randint(low + loc, high + loc + 1)
                         for (low, high, loc) in zip(lows, highs, locs)])
        outs = np.array([rl.randint.pmf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.pmf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([      0,  1000000,        500,  -1000001,  1000001,       10,      10])
        lows = np.array([      0,        0,          0,  -1000000,        0,       10,      10])
        highs= np.array([1000000,  1000000,    1000000,         0,  1000000,       10,      10])
        locs = np.array([      0,        0,          0,         0,        0,        0,       5])
        outs = np.array([rl.randint.pmf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.pmf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.randint.pmf(k, 0, 10)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.pmf(5, low, 10)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.pmf(5, 0, high)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.pmf(5, 0, 10, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.CDF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintCDF:
    def test_01(self):
        ks   = np.array([  0,   2,   4,  10,  -5, 100, 101,  50,  -1,   5,  10, 999999,   5,  20, 170])
        lows = np.array([  0,   0,   0,   3,   0, 100, 100, -10,   5,   5,   0,      0,   0,  10, 100])
        highs= np.array([  4,   4,   4,   7,   4, 100, 100,  10,   5,   5, 1000000, 1000000, 4,  20, 300])
        locs = np.array([  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,      0,   2,   5, 100])
        outs = np.array([rl.randint.cdf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.cdf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(101)
        lows = rng.randint(-500, 500, 1000)
        highs= lows + rng.randint(0, 200, 1000)
        locs = rng.randint(-100, 100, 1000)
        ks   = np.array([rng.randint(low + loc - 10, high + loc + 11)
                         for (low, high, loc) in zip(lows, highs, locs)])
        outs = np.array([rl.randint.cdf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.cdf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([      0,  1000000,  -1000001,   1000001,    500000,       10,       10])
        lows = np.array([      0,        0,  -1000000,         0,         0,       10,       10])
        highs= np.array([1000000,  1000000,         0,   1000000,   1000000,       10,       10])
        locs = np.array([      0,        0,         0,         0,         0,        0,        5])
        outs = np.array([rl.randint.cdf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.cdf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.5, 1.5, float('inf'), float('nan'), "x"]:
            with pytest.raises(Exception):
                rl.randint.cdf(k, 0, 4)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.cdf(5, low, 10)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.cdf(5, 0, high)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "bad"]:
            with pytest.raises(Exception):
                rl.randint.cdf(5, 0, 4, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.SF(k, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintSF:
    def test_01(self):
        ks   = np.array([ -1,   0,   1,   4,   5,   3,   0,  10, -100,  10,  11, 500, 999,   5, 100, 200])
        lows = np.array([  0,   0,   0,   0,   0,  -2,  -5,   5,   0,  10,  10,   0,   0,   0,  50, 100])
        highs= np.array([  4,   4,   4,   4,   4,   2,   5,  15,  10,  10,  10, 1000, 1000,  4, 150, 300])
        locs = np.array([  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   2,  20,  50])
        outs = np.array([rl.randint.sf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.sf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(202)
        lows = rng.randint(-500, 500, 1000)
        highs= lows + rng.randint(0, 200, 1000)
        locs = rng.randint(-100, 100, 1000)
        ks   = np.array([rng.randint(low + loc - 10, high + loc + 11)
                         for (low, high, loc) in zip(lows, highs, locs)])
        outs = np.array([rl.randint.sf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.sf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([      0,  1000000,  -1000001,   1000001,    500000,      10,      10])
        lows = np.array([      0,        0,  -1000000,         0,         0,      10,      10])
        highs= np.array([1000000,  1000000,         0,   1000000,   1000000,      10,      10])
        locs = np.array([      0,        0,         0,         0,         0,       0,       5])
        outs = np.array([rl.randint.sf(int(k), int(low), int(high), int(loc))
                         for (k, low, high, loc) in zip(ks, lows, highs, locs)])
        refs = sc.randint.sf(ks, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.5, 1.5, float('inf'), float('nan'), "x"]:
            with pytest.raises(Exception):
                rl.randint.sf(k, 0, 4)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "a"]:
            with pytest.raises(Exception):
                rl.randint.sf(5, low, 10)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "b"]:
            with pytest.raises(Exception):
                rl.randint.sf(5, 0, high)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "bad"]:
            with pytest.raises(Exception):
                rl.randint.sf(0, 0, 10, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.PPF(q, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintPPF:
    def test_01(self):
        qs   = np.array([1.0, 0.5, 0.25, 0.75, 0.999999999, 0.000000001, 0.5, 0.5, 0.5, 0.28, 0.56, 0.28, 7/29, 29/35])
        lows = np.array([  1,   1,    1,    1,          10,          10,   0,  -10, -20, 0, 0, 3, 0, 0])
        highs= np.array([  6,   6,    6,    6,          20,          20,  10,   -1,  50, 24, 24, 27, 28, 34])
        locs = np.array([  0,   0,    2,   -3,           0,           0,  10,    5,   0, 0, 0, 0, 0, 0])
        outs = np.array([rl.randint.ppf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.ppf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(303)
        lows = rng.randint(-200, 200, 500)
        highs= lows + rng.randint(1, 200, 500)
        locs = rng.randint(-50, 50, 500)
        qs   = rng.rand(500)
        mask = qs > 0
        qs, lows, highs, locs = qs[mask], lows[mask], highs[mask], locs[mask]
        outs = np.array([rl.randint.ppf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.ppf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([ 0,  1,  1,     0.5, 0.999999999, .000000001])
        lows = np.array([-5, -5, 10,       0,          10,         10])
        highs= np.array([ 5,  5, 20, 1000000,          20,         20])
        locs = np.array([ 0,  0,  0,       0,           0,          0])
        outs = np.array([rl.randint.ppf(q, int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = np.array([                             -5,                                   5,         sc.randint.ppf(1.0, 10, 21),
                         sc.randint.ppf(0.5, 0, 1000001), sc.randint.ppf(0.999999999, 10, 21), sc.randint.ppf(0.000000001, 10, 21),])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.randint.ppf(q, 0, 10, 0)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.ppf(0.5, low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.ppf(0.5, 0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.ppf(0.5, 0, 10, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.ISF(q, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintISF:
    def test_01(self):
        qs   = np.array([0.0, 0.5, 0.25, 0.75, 0.999999999, 0.000000001, 0.5, 0.5, 0.5, 0.28, 0.56, 0.28, 7/29, 29/35, 0.3, 0.5, 0.25, 0.5, 0.75, 0.1, 0.05])
        lows = np.array([  1,   1,    1,    1,          10,          10,   0,  -10, -20,    0,    0,    3,    0,     0,   2,   0,    0,   0,    0,   0,    0])
        highs= np.array([  6,   6,    6,    6,          20,          20,  10,   -1,  50,   24,   24,   27,   28,    34,   9, 100,    3,   3,    3,   9,   19])
        locs = np.array([  0,   0,    2,   -3,           0,           0,  10,    5,   0,    0,    0,    0,    0,     0,   0,   0,    0,   0,    0,   0,    0])
        outs = np.array([rl.randint.isf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.isf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(404)
        lows = rng.randint(-200, 200, 500)
        highs= lows + rng.randint(1, 200, 500)
        locs = rng.randint(-50, 50, 500)
        qs   = rng.rand(500)
        mask = qs < 1
        qs, lows, highs, locs = qs[mask], lows[mask], highs[mask], locs[mask]
        outs = np.array([rl.randint.isf(float(q), int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = sc.randint.isf(qs, lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([  0,   1,   1,   0,   0.5,   0,   1,  1e-300,  5e-324, 1 - 1e-15, 0.9999999999,                             0.5,          0.5,      0,      1])
        lows = np.array([ -5,  -5,  10,  10,     5,   5,  -3,       0,       2,         0,            1,                               0,            0,      0,      0])
        highs= np.array([  5,   5,  20,  20,     5,   5,  -3,     100,       9,       100,            6,                         1000000,       10**12, 10**12, 10**12])
        locs = np.array([  0,   0,   7,   7,     0,  10,   2,       0,       0,         0,            0,                               0,            0,      0,      0])
        outs = np.array([rl.randint.isf(q, int(low), int(high), int(loc))
                         for (q, low, high, loc) in zip(qs, lows, highs, locs)])
        refs = np.array([  5,  -5,  17,  27,     5,  15,  -1,     100,       9,         0,            1, sc.randint.isf(0.5, 0, 1000001), 500000000000, 10**12,      0])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(q, 0, 10, 0)
 
    def test_05(self):
        for low in [-0.5, 1.5, 15, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(0.5, low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(0.5, 0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.isf(0.5, 0, 10, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.MEDIAN(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintMedian:
    def test_01(self):
        lows = np.array([  0,   0,   0,   0,  -5,   7,   7, -100,  10,  10,   1,   1,  10])
        highs= np.array([  4,   3,   4,   3,   5,   7,   7,  100,  20,  20,   2,   2,  20])
        locs = np.array([  0,   0,   5,  10,   0,   0,   3,    0,   0,   5,   0,  10,  -5])
        outs = np.array([rl.randint.median(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.median(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(404)
        lows = rng.randint(-1000, 1000, 1000)
        highs= lows + rng.randint(0, 1000, 1000)
        locs = rng.randint(-50, 50, 1000)
        outs = np.array([rl.randint.median(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.median(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      5,       0,  -1000000,     0])
        highs= np.array([      5, 1000000,         0,     1])
        locs = np.array([      0,       0,         0, -1000])
        outs = np.array([rl.randint.median(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.median(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.median(5, 3, 0)
 
    def test_05(self):
        for low in [1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.median(low, 3, 0)
 
    def test_06(self):
        for high in [1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.median(1, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "xyz"]:
            with pytest.raises(Exception):
                rl.randint.median(1, 3, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.MEAN(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintMean:
    def test_01(self):
        lows = np.array([  0,   2,   2,  -5,  -5,  10,  10, -10,  -10,   0,   5, 100,  5])
        highs= np.array([  2,   4,   4,   5,   5,  11,  11,  -5,   -5,  10,  15, 200,  7])
        locs = np.array([  0,   0,   5,   0,  10,   0,   5,   0,    5,   0,   0,   0, 10])
        outs = np.array([rl.randint.mean(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.mean(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-100, 100, 1000)
        highs= lows + rng.randint(1, 201, 1000)
        locs = rng.randint(-20, 20, 1000)
        outs = np.array([rl.randint.mean(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.mean(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      0,  -1000000,     0])
        highs= np.array([1000000,         0,     1])
        locs = np.array([      0,         0, -1000])
        outs = np.array([rl.randint.mean(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.mean(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03b(self):
        assert rl.randint.mean(10, 10, 0) == 10.0
        assert rl.randint.mean(10, 10, 5) == 15.0
        assert rl.randint.mean(-7, -7, 3) == -4.0
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.mean(10, 5, 0)
 
    def test_05(self):
        for low in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.mean(low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.mean(0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.mean(0, 10, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.VAR(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintVar:
    def test_01(self):
        lows = np.array([  0,   2,   2,  -3,  -3,  10,  10, 100, 100, -50, -100,   5,   5])
        highs= np.array([  1,   4,   4,   3,   4,  11,  11, 200, 200,  50,  100,  15,  15])
        locs = np.array([  0,   0,   5,   0,  10,   0,   5,   0,  -5,   0,    0,   0,  10])
        outs = np.array([rl.randint.var(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.var(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-100, 100, 1000)
        highs= lows + rng.randint(1, 201, 1000)
        locs = rng.randint(-20, 20, 1000)
        outs = np.array([rl.randint.var(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.var(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      0,  -1000000,     0])
        highs= np.array([1000000,         0,     1])
        locs = np.array([      0,         0, -1000])
        outs = np.array([rl.randint.var(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.var(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03b(self):
        assert rl.randint.var(10, 10, 0) == 0.0
        assert rl.randint.var(10, 10, 5) == 0.0
        assert rl.randint.var(-7, -7, 3) == 0.0
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.var(5, 4, 0)
 
    def test_05(self):
        for low in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.var(low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.var(0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.var(0, 10, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.STD(low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintStd:
    def test_01(self):
        lows = np.array([  0,   2,   2,  -3,  -3,  10,  10, 100, 100, -50, -100,   5,   5])
        highs= np.array([  1,   4,   4,   3,   4,  11,  11, 200, 200,  50,  100,  15,  15])
        locs = np.array([  0,   0,   5,   0,  10,   0,   5,   0,  -5,   0,    0,   0,  10])
        outs = np.array([rl.randint.std(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.std(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        lows = rng.randint(-100, 100, 1000)
        highs= lows + rng.randint(1, 201, 1000)
        locs = rng.randint(-20, 20, 1000)
        outs = np.array([rl.randint.std(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.std(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        lows = np.array([      0,  -1000000,     0])
        highs= np.array([1000000,         0,     1])
        locs = np.array([      0,         0, -1000])
        outs = np.array([rl.randint.std(int(low), int(high), int(loc))
                         for (low, high, loc) in zip(lows, highs, locs)])
        refs = sc.randint.std(lows, highs + 1, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03b(self):
        assert rl.randint.std(10, 10, 0) == 0.0
        assert rl.randint.std(10, 10, 5) == 0.0
        assert rl.randint.std(-7, -7, 3) == 0.0
 
    def test_04(self):
        with pytest.raises(Exception):
            rl.randint.std(5, 4, 0)
 
    def test_05(self):
        for low in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.std(low, 10, 0)
 
    def test_06(self):
        for high in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.std(0, high, 0)
 
    def test_07(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.std(0, 10, loc)

#-----------------------------------------------------------------------------#
# ---- RANDINT.INTERVAL(confidence, low, high, loc)
#-----------------------------------------------------------------------------#
class TestRandintInterval:
    def test_01(self):
        confs= np.array([0.95, 0.90, 0.80, 0.99, 0.75, 0.50, 0.50, 0.95, 0.95, 0.90, 0.99, 0.80, 0.80])
        lows = np.array([   0,    2,    2,   -3,   -3,   10,   10,  100,  100,  -50, -100,    5,    5])
        highs= np.array([   1,    4,    4,    3,    4,   11,   11,  200,  200,   50,  100,   15,   15])
        locs = np.array([   0,    0,    5,    0,   10,    0,    5,    0,   -5,    0,    0,    0,   10])
        assert all(
            rl.randint.interval(float(c), int(low), int(high), int(loc))
            == sc.randint.interval(c, low, high + 1, loc)
            for (c, low, high, loc) in zip(confs, lows, highs, locs)
        )
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        confs= rng.uniform(0.00001, 0.99999, 1000)
        lows = rng.randint(-100, 100, 1000)
        highs= lows + rng.randint(1, 201, 1000)
        locs = rng.randint(-20, 20, 1000)
        assert all(
            rl.randint.interval(float(c), int(low), int(high), int(loc))
            == sc.randint.interval(c, low, high + 1, loc)
            for (c, low, high, loc) in zip(confs, lows, highs, locs)
        )
 
    def test_03(self):
        confs= np.array([0.80, 0.99, 0.95, 0.90])
        lows = np.array([   0,   10,     0, -1000000])
        highs= np.array([1000000, 10, 1000000,        0])
        locs = np.array([   0,    5,     0,        0])
        assert all(
            rl.randint.interval(float(c), int(low), int(high), int(loc))
            == sc.randint.interval(c, low, high + 1, loc)
            for (c, low, high, loc) in zip(confs, lows, highs, locs)
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.randint.interval(conf, 0, 10, 0)
 
    def test_05(self):
        with pytest.raises(Exception):
            rl.randint.interval(0.95, 5, 4, 0)
 
    def test_06(self):
        for low in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.interval(0.95, low, 10, 0)
 
    def test_07(self):
        for high in [-0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.interval(0.95, 0, high, 0)
 
    def test_08(self):
        for loc in [-0.1, 1.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.randint.interval(0.95, 0, 10, loc)
