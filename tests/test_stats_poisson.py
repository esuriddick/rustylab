#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
from rustylab import stats as rl
import numpy as np
import mpmath as mp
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
class TestPoissonExamples:
    def test_rvs(self):
        assert rl.poisson.rvs(3.5, 0, 5, 123).to_list() == [3, 3, 2, 1, 5]
        assert rl.poisson.rvs(0, 10, 3).to_list() == [10, 10, 10]
        assert rl.poisson.rvs(25, 0, 3, 123).to_list() == [18, 26, 30]

    def test_pmf(self):
        assert rl.poisson.pmf(3, 2, 0) == 0.1804470443154836
        assert rl.poisson.pmf(5, 4, 1) == 0.19536681481316456
        assert rl.poisson.pmf(0, 0, 0) == 1.0

    def test_cdf(self):
        assert rl.poisson.cdf(0, 1, 0) == 0.36787944117144245
        assert rl.poisson.cdf(-1, 1, 0) == 0.0
        assert rl.poisson.cdf(2, 1, 1) == 0.7357588823428846

    def test_sf(self):
        assert rl.poisson.sf(0, 1, 0) == 0.6321205588285577
        assert rl.poisson.sf(-1, 1, 0) == 1.0
        assert rl.poisson.sf(2, 1, 1) == 0.26424111765711533

    def test_ppf(self):
        assert rl.poisson.ppf(0.5, 1, 0) == 1.0
        assert rl.poisson.ppf(0.0, 1, 0) == 0.0
        assert rl.poisson.ppf(0.5, 1, 2) == 3.0

    def test_isf(self):
        assert rl.poisson.isf(0.5, 3.0) == 3.0
        assert rl.poisson.isf(0.1, 10.0) == 14.0
        assert rl.poisson.isf(0.01, 10.0, 5) == 23.0

    def test_median(self):
        assert rl.poisson.median(1) == 1
        assert rl.poisson.median(2) == 2
        assert rl.poisson.median(0, 5) == 5

    def test_mean(self):
        assert rl.poisson.mean(1.0, 0) == 1.0
        assert rl.poisson.mean(2.5, 3) == 5.5
        assert rl.poisson.mean(0.0, 5) == 5.0

    def test_var(self):
        assert rl.poisson.var(1.0, 0) == 1.0
        assert rl.poisson.var(2.5, 3) == 2.5
        assert rl.poisson.var(0.0, 5) == 0.0

    def test_std(self):
        assert rl.poisson.std(1.0, 0) == 1.0
        assert rl.poisson.std(2.5, 3) == 1.5811388300841898
        assert rl.poisson.std(0.0, 5) == 0.0

    def test_interval(self):
        assert rl.poisson.interval(0.95, 5.0) == (1.0, 10.0)
        assert rl.poisson.interval(0.99, 2.0, 1) == (1.0, 7.0)
        assert rl.poisson.interval(0.27, 6.0) == (5.0, 7.0)

#-----------------------------------------------------------------------------#
# ---- POISSON.RVS(mu, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestPoissonRVS:
    def test_01(self):
        params = [
            (2,    0,  3,      123),
            (5,    0,  5,      999),
            (3,    5,  100,    42),
            (10.0, 0,  10,     123),
            (3.0,  0,  5000,   123),
            (1000, 0,  5000,   123),
            (20,   0,  2000,   123),
            (0.0,  0,  10,     123),
            (0.0,  5,  10,     123),
        ]
        for mu, loc, size, seed in params:
            out = rl.poisson.rvs(mu, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, np.integer) for x in out)
            assert np.all(out >= loc)
            if mu == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_02(self):
        rng   = np.random.RandomState(11)
        mus   = rng.uniform(1.0, 100.0, 10)
        locs  = rng.randint(-100, 100, 10)
        seeds = rng.randint(0, 1_000_000, 10)
        n = 100000
 
        for mu, loc, seed in zip(mus, locs, seeds):
            out1 = rl.poisson.rvs(mu, int(loc), 50, int(seed)).to_numpy()
            out2 = rl.poisson.rvs(mu, int(loc), 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for mu, loc, seed in zip(mus, locs, seeds):
            samples = np.array(rl.poisson.rvs(mu, int(loc), n, int(seed)))
            se_mean = np.sqrt(mu / n)
            se_var  = np.sqrt((mu + 2 * mu ** 2) / n)
            assert abs(samples.mean() - (loc + mu)) < 6 * se_mean
            assert abs(samples.var() - mu) < 6 * se_var
 
    def test_03(self):
        params = [
            (1e-12, 0,       1000,   123),
            (1e6,   0,       1000,   123),
            (50.0,  10**9,   1000,   123),
            (50.0,  -10**9,  1000,   123),
            (0.0,   10**9,   100,    123),
            (10.0,  0,       500000, 123),
        ]
        for mu, loc, size, seed in params:
            out = rl.poisson.rvs(mu, loc, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(out >= loc)
            if mu == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.poisson.rvs(mu, 0, 5)
 
    def test_05(self):
        for loc in ["abc"]:
            with pytest.raises(Exception):
                rl.poisson.rvs(5.0, loc, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.poisson.rvs(5.0, 0, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.poisson.rvs(5.0, 0, 5, random_state)

#-----------------------------------------------------------------------------#
# ---- POISSON.PMF(k, mu, loc)
#-----------------------------------------------------------------------------#
def poisson_pmf_exact(k, mu, loc=0):
        ks = k - loc
        if ks < 0:
            return 0.0
        mu = mp.mpf(mu)
        if mu == 0:
            return 1.0 if ks == 0 else 0.0
        return float(mu ** ks * mp.e ** (-mu) / mp.factorial(ks))

class TestPoissonPMF:
    def test_01(self):
        ks   = np.array([0,   0,   1,   3,   10,  20,  50,  100, 0,    5,    300,  5,    900,  171,  171,  5,   100,  170])
        mus  = np.array([0.0, 1.0, 0.0, 2.0, 5.0, 20., 30., 80., 0.0,  0.1,  250., 1e-12,900., 200., 300., 3.0, 50.,  70.])
        locs = np.array([0,   0,   0,   0,   0,   0,   0,   0,   0,    0,    0,    0,    0,    0,    0,    2,   50,   100])
        outs = np.array([rl.poisson.pmf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.pmf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks   = np.array([rng.randint(loc, loc + int(mu) + 50) for (mu, loc) in zip(mus, locs)])
        outs = np.array([rl.poisson.pmf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.pmf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([0,    1000, 500,  0,    5,    100,  900,  171,  300])
        mus  = np.array([1e-12,1e3,  500., 1e6,  1e-6, 1e-12,900., 200., 250.])
        locs = np.array([0,    0,    0,    0,    0,    0,    0,    0,    0])
        outs = np.array([rl.poisson.pmf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = np.array([poisson_pmf_exact(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.pmf(5, mu)
 
    def test_05(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.pmf(5, 1.0, loc)
 
    def test_06(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.pmf(k, 1.0)

#-----------------------------------------------------------------------------#
# ---- POISSON.CDF(k, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonCDF:
    def test_01(self):
        ks   = np.array([0,   0,   1,   2,   5,   10,  100, 0,    1,   10,   300,  5,    900,  171,  171,  5,   100,  170])
        mus  = np.array([0.0, 1.0, 0.0, 2.0, 5.0, 10., 100.,0.0,  0.0, 1e-12,300., 1000.,1000.,200., 300., 3.0, 200., 300.])
        locs = np.array([0,   0,   0,   0,   0,   0,   0,   0,    0,   0,    0,    0,    0,    0,    0,    2,   50,   100])
        outs = np.array([rl.poisson.cdf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.cdf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks   = np.array([rng.randint(loc, loc + int(mu) + 50) for (mu, loc) in zip(mus, locs)])
        outs = np.array([rl.poisson.cdf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.cdf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([0,    1000, 500,  0,    5,    10,   900,  171,  300,  0,   20])
        mus  = np.array([1e-12,1e3,  500., 1e6,  1e-6, 1e-12,900., 200., 300., 0.0, 20.])
        locs = np.array([0,    0,    0,    0,    0,    0,    0,    0,    0,    0,   0])
        outs = np.array([rl.poisson.cdf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.cdf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.cdf(5, mu)
 
    def test_05(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.cdf(5, 1.0, loc)
 
    def test_06(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.cdf(k, 1.0)

#-----------------------------------------------------------------------------#
# ---- POISSON.SF(k, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonSF:
    def test_01(self):
        ks   = np.array([0,   0,   1,   2,   5,   10,  100, 0,    1,   10,   300,  5,    900,  171,  171,  5,   100,  170])
        mus  = np.array([0.0, 1.0, 0.0, 2.0, 5.0, 10., 100.,0.0,  0.0, 1e-12,300., 1000.,1000.,200., 300., 3.0, 200., 300.])
        locs = np.array([0,   0,   0,   0,   0,   0,   0,   0,    0,   0,    0,    0,    0,    0,    0,    2,   50,   100])
        outs = np.array([rl.poisson.sf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.sf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks   = np.array([rng.randint(loc, loc + int(mu) + 50) for (mu, loc) in zip(mus, locs)])
        outs = np.array([rl.poisson.sf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.sf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks   = np.array([0,    1,    1000, 500,  0,    5,    10,   900,  171,  300,  0,   20])
        mus  = np.array([1e-12,1e-4, 1e3,  500., 1e6,  1e-6, 1e-12,900., 200., 300., 0.0, 20.])
        locs = np.array([0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,   0])
        outs = np.array([rl.poisson.sf(int(k), mu, int(loc)) for (k, mu, loc) in zip(ks, mus, locs)])
        refs = sc.poisson.sf(ks, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.sf(5, mu)
 
    def test_05(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.sf(5, 1.0, loc)
 
    def test_06(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.sf(k, 1.0)

#-----------------------------------------------------------------------------#
# ---- POISSON.PPF(q, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonPPF:
    def test_01(self):
        qs   = np.array([0.5,  0.5,  0.5,  0.75, 0.123456789, 0.999999, 0.000001, 0.95, 0.99, 0.01, 0.5])
        mus  = np.array([1.0,  5.0,  0.0,  1.0,  5.0,         100.,     100.,      1.0,  1.0,  1.0,  300.])
        locs = np.array([0,    0,    0,    0,    0,            0,        0,         0,    0,    0,    100])
        outs = np.array([rl.poisson.ppf(q, mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.ppf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.poisson.ppf(0.0, 1.0, 0) == 0
        assert rl.poisson.ppf(0.0, 10.0, 5) == 5
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        qs   = rng.uniform(0.000001, 0.999999, 1000)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.ppf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.ppf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([1e-12, 1 - 1e-12, 0.5,  0.999999, 0.000001, 0.123456789, 0.75,  0.5])
        mus  = np.array([1e3,   1e3,        1e3,  100.,     100.,     500.,        1e6,   1e-12])
        locs = np.array([0,     0,          0,    0,        0,        0,           -50,   0])
        outs = np.array([rl.poisson.ppf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.ppf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.isinf(rl.poisson.ppf(1.0, 20., 0))
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.ppf(q, 1.0, 0)
 
    def test_05(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.ppf(0.5, mu, 0)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.ppf(0.5, 1.0, loc)

#-----------------------------------------------------------------------------#
# ---- POISSON.ISF(q, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonISF:
    def test_01(self):
        qs   = np.array([0.5,  0.5,  0.5,  0.75, 0.123456789, 0.999999, 0.000001, 0.95, 0.99, 0.01, 0.5,  0.25])
        mus  = np.array([1.0,  5.0,  0.0,  1.0,  5.0,         100.,     100.,     1.0,  1.0,  1.0,  300., 20.])
        locs = np.array([0,    0,    0,    0,    0,           0,        0,        0,    0,    0,    100,  5])
        outs = np.array([rl.poisson.isf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.isf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.poisson.isf(1.0, 1.0, 0) == 0
        assert rl.poisson.isf(1.0, 10.0, 5) == 5
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        qs   = rng.uniform(0.000001, 0.999999, 1000)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.isf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.isf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs   = np.array([1e-12, 1 - 1e-12, 0.5,  0.999999, 0.000001, 0.123456789, 0.75,  0.5,    1e-12, 0.5])
        mus  = np.array([1e3,   1e3,       1e3,  100.,     100.,     500.,        1e6,   1e-12,  1e-6,  0.0])
        locs = np.array([0,     0,         0,    0,        0,        0,           -50,   0,      0,     7])
        outs = np.array([rl.poisson.isf(float(q), mu, int(loc)) for (q, mu, loc) in zip(qs, mus, locs)])
        refs = sc.poisson.isf(qs, mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.isinf(rl.poisson.isf(0.0, 20., 0))
        assert rl.poisson.isf(0.0, 0.0, 3) == 3
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.isf(q, 1.0, 0)
 
    def test_05(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.isf(0.5, mu, 0)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.isf(0.5, 1.0, loc)

#-----------------------------------------------------------------------------#
# ---- POISSON.MEDIAN(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonMedian:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9,  1e6])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0,    -5])
        outs = np.array([rl.poisson.median(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.median(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.median(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.median(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1.9999, 2.0001, 1.999999, 2.000001])
        locs = np.array([0,    0,    0,    0,    0,    7,    0,      0,      0,        0])
        outs = np.array([rl.poisson.median(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.median(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.median(mu, 0)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.median(1.0, loc)

#-----------------------------------------------------------------------------#
# ---- POISSON.MEAN(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonMean:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9,  1e6])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0,    -5])
        outs = np.array([rl.poisson.mean(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.mean(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.mean(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.mean(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1e9])
        locs = np.array([0,    0,    0,    0,    0,    7,    -3])
        outs = np.array([rl.poisson.mean(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.mean(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.mean(mu, 0)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.mean(1.0, loc)

#-----------------------------------------------------------------------------#
# ---- POISSON.VAR(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonVar:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0])
        outs = np.array([rl.poisson.var(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.var(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.var(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.var(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1e9,  1.9999, 2.0001, 1.999999, 2.000001])
        locs = np.array([0,    0,    0,    0,    0,    7,    -3,   0,      0,      0,        0])
        outs = np.array([rl.poisson.var(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.var(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.var(mu)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.var(1.0, loc)

#-----------------------------------------------------------------------------#
# ---- POISSON.STD(mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonStd:
    def test_01(self):
        mus  = np.array([1.0,  2.0,  10.0, 0.0,  0.0001, 100.0, 1.0,  0.000001, 1e6,  2.0,  0.5,  1.5,  9.9])
        locs = np.array([0,    0,    0,    0,    0,      0,     5,    0,        0,    -3,   0,    0,    0])
        outs = np.array([rl.poisson.std(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.std(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng  = np.random.RandomState(123)
        mus  = rng.uniform(0.1, 500.0, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.poisson.std(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.std(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        mus  = np.array([1e-6, 1e6,  1e3,  1.,   0.0,  500., 1e9,  1.9999, 2.0001, 1.999999, 2.000001])
        locs = np.array([0,    0,    0,    0,    0,    7,    -3,   0,      0,      0,        0])
        outs = np.array([rl.poisson.std(mu, int(loc)) for (mu, loc) in zip(mus, locs)])
        refs = sc.poisson.std(mus, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.std(mu)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.std(1.0, loc)

#-----------------------------------------------------------------------------#
# ---- POISSON.INTERVAL(confidence, mu, loc)
#-----------------------------------------------------------------------------#
class TestPoissonInterval:
    def test_01(self):
        confs = np.array([0.95, 0.90, 0.80, 0.95, 0.90, 0.99, 0.99, 0.75, 0.50, 0.95, 0.90, 0.95, 0.80])
        mus   = np.array([5.0,  2.0,  2.0,  0.1,  3.5,  10.0, 10.0, 1.0,  1.0,  100., 50.,  20.,  15.])
        locs  = np.array([0,    0,    5,    0,    10,   0,    5,    0,    0,    0,    0,    0,    10])
        assert all(
            rl.poisson.interval(float(c), mu, int(loc)) == sc.poisson.interval(c, mu, loc)
            for (c, mu, loc) in zip(confs, mus, locs)
        )
 
    def test_02(self):
        rng   = np.random.RandomState(123)
        confs = rng.uniform(0.00001, 0.99999, 1000)
        mus   = rng.uniform(0.1, 500.0, 1000)
        locs  = rng.randint(-100, 100, 1000)
        assert all(
            rl.poisson.interval(float(c), mu, int(loc)) == sc.poisson.interval(c, mu, loc)
            for (c, mu, loc) in zip(confs, mus, locs)
        )
 
    def test_03(self):
        confs = np.array([0.80, 0.99, 0.95, 0.90, 0.80, 0.99, 0.95])
        mus   = np.array([1e-6, 1e6,  1e3,  500., 0.0,  20.,  5.])
        locs  = np.array([0,    0,    0,    7,    0,    5,    -3])
        assert all(
            rl.poisson.interval(float(c), mu, int(loc)) == sc.poisson.interval(c, mu, loc)
            for (c, mu, loc) in zip(confs, mus, locs)
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.interval(conf, 5.0, 0)
 
    def test_05(self):
        for mu in [-0.1, -1.0, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.interval(0.95, mu, 0)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.poisson.interval(0.95, 5.0, loc)
