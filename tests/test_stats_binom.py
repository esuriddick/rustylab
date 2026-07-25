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
class TestBinomExamples:
    def test_rvs(self):
        assert rl.binom.rvs(20, 0.1, 0, 3, 123).to_list() == [1, 2, 1]
        assert rl.binom.rvs(20, 0, 0, 1).to_list() == [0]
        assert rl.binom.rvs(500, 0.5, 0, 3, 123).to_list() == [253, 259, 245]

    def test_pmf(self):
        assert rl.binom.pmf(3, 20, 0.1) == 0.1901198713761989
        assert rl.binom.pmf(0, 20, 0) == 1.0
        assert rl.binom.pmf(300, 500, 0.5) == 1.544255011223464e-06
 
    def test_cdf(self):
        assert rl.binom.cdf(3, 20, 0.1) == 0.8670466765656649
        assert rl.binom.cdf(0, 20, 0) == 1.0
        assert rl.binom.cdf(300, 500, 0.5) == 0.9999970742217401
 
    def test_sf(self):
        assert rl.binom.sf(3, 20, 0.1) == 0.1329533234343351
        assert rl.binom.sf(0, 20, 0) == 0.0
        assert rl.binom.sf(300, 500, 0.5) == 2.9257782599031375e-06
 
    def test_ppf(self):
        assert rl.binom.ppf(0.86704667656566, 20, 0.1) == 3
        assert rl.binom.ppf(0.75, 20, 0.75) == 16
        assert rl.binom.ppf(0.8125, 5, 0.5) == 3

    def test_isf(self):
        assert rl.binom.isf(0.25, 20, 0.75) == 16
        assert rl.binom.isf(0.1875, 5, 0.5) == 3
        assert rl.binom.isf(0.132953323434335, 20, 0.1) == 4
 
    def test_median(self):
        assert rl.binom.median(20, 0.5) == 10
        assert rl.binom.median(20, 0.75) == 15
        assert rl.binom.median(20, 0.725) == 15
 
    def test_mean(self):
        assert rl.binom.mean(20, 0.5) == 10.0
        assert rl.binom.mean(20, 0.75) == 15.0
        assert rl.binom.mean(20, 0.75, 3) == 18.0
 
    def test_var(self):
        assert rl.binom.var(20, 0.5) == 5.0
        assert rl.binom.var(20, 0.75) == 3.75
        assert rl.binom.var(20, 0.75, 3) == 3.75
 
    def test_std(self):
        assert rl.binom.std(100, 0.5) == 5.0
        assert rl.binom.std(100, 0.75) == 4.330127018922194
        assert rl.binom.std(100, 0.75, 3) == 4.330127018922194
 
    def test_interval(self):
        assert rl.binom.interval(0.95, 20, 0.1) == (0, 5)
        assert rl.binom.interval(0.90, 20, 0.75) == (12, 18)
        assert rl.binom.interval(0.80, 5, 0.5) == (1, 4)

#-----------------------------------------------------------------------------#
# ---- BINOM.RVS(n, p, loc, size, random_state)
#-----------------------------------------------------------------------------#
class TestBinomRVS:
    def test_01(self):
        params = [
            (20,  0.1, 0,  3,      123),
            (50,  0.3, 0,  5,      999),
            (10,  0.5, 5,  100,    42),
            (100, 0.2, 0,  5000,   123),
            (100, 0.2, 10, 5000,   123),
            (20,  0.1, 0,  2000,   123),
            (200, 0.3, 0,  2000,   123),
            (20,  0.0, 0,  10,     123),
            (20,  1.0, 0,  10,     123),
            (0,   0.5, 0,  10,     123),
        ]
        for nt, p, loc, size, seed in params:
            out = rl.binom.rvs(nt, p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, np.integer) for x in out)
            assert np.all((out >= loc) & (out <= loc + nt))
            if p == 0.0 or nt == 0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + nt))
 
    def test_02(self):
        rng      = np.random.RandomState(11)
        n_trials = rng.randint(5, 300, 10)
        ps       = rng.uniform(0.05, 0.95, 10)
        locs     = rng.randint(-100, 100, 10)
        seeds    = rng.randint(0, 1_000_000, 10)
        n = 100000
 
        for nt, p, loc, seed in zip(n_trials, ps, locs, seeds):
            out1 = rl.binom.rvs(int(nt), p, int(loc), 50, int(seed)).to_numpy()
            out2 = rl.binom.rvs(int(nt), p, int(loc), 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for nt, p, loc, seed in zip(n_trials, ps, locs, seeds):
            samples = rl.binom.rvs(int(nt), p, int(loc), n, int(seed)).to_numpy()
            q       = 1.0 - p
            var     = nt * p * q
            mu4     = nt * p * q * (1 + (3 * nt - 6) * p * q)
            se_mean = np.sqrt(var / n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + nt * p)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
    def test_03(self):
        params = [
            (1000,  1e-12,     0,       1000,   123),
            (1000,  1 - 1e-12, 0,       1000,   123),
            (10**6, 0.5,       0,       1000,   123),
            (10,    0.5,       10**9,   1000,   123),
            (10,    0.0,       10**9,   100,    123),
            (10,    1.0,       10**9,   100,    123),
            (50,    0.3,       0,       500000, 123),
        ]
        for nt, p, loc, size, seed in params:
            out = rl.binom.rvs(nt, p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert np.all((out >= loc) & (out <= loc + nt))
            if p == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + nt))
 
    def test_04(self):
        for p in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, p, 0, 5)
 
    def test_05(self):
        for n in [-1, "abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(n, 0.5, 0, 5)
 
    def test_06(self):
        for loc in ["abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, 0.5, loc, 5)
 
    def test_07(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, 0.5, 0, size)
 
    def test_08(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.binom.rvs(10, 0.5, 0, 5, random_state)

#-----------------------------------------------------------------------------#
# ---- BINOM.PMF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomPMF:
    def test_01(self):
        ks = np.array([0, 0, 1, 2, 3, 170, 171, 50, 0, 20, 10, 10, 300, 5, 900, 171, 171, 5, 100, 170])
        ns = np.array([0, 1, 1, 5, 10, 170, 200, 200, 20, 20, 20, 20, 500, 1000, 1000, 200, 200, 10, 200, 300])
        ps = np.array([0.5, 0.5, 0.5, 0.3, 0.1, 0.5, 0.5, 0.2, 0.0, 1.0, 1e-12, 1 - 1e-12, 0.5, 0.01, 0.9, 0.8, 0.9, 0.5, 0.3, 0.4])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 50, 100])
        outs = np.array([rl.binom.pmf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.pmf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks = np.array([rng.randint(loc, loc + n + 1) for (n, loc) in zip(ns, locs)])
        outs = np.array([rl.binom.pmf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.pmf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1000, 0, 1000, 500, 170, 171, 300, 900, 5, 50, 105])
        ns = np.array([1000, 1000, 1000, 1000, 1000, 170, 200, 500, 1000, 1000, 200, 200])
        ps = np.array([1e-12, 1 - 1e-12, 0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.9, 0.01, 0.2, 0.3])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -30, 50])
        outs = np.array([rl.binom.pmf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.pmf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(k, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(5, 10, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.pmf(0, n, 0.5)
 
    def test_08(self):
        with pytest.raises(Exception):
            rl.binom.pmf(20, 10, 0.5, loc=5)

#-----------------------------------------------------------------------------#
# ---- BINOM.CDF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomCDF:
    def test_01(self):
        ks = np.array([0, 0, 1, 2, 3, 170, 171, 50, 0, 20, 10, 10, 300, 5, 900, 171, 171, 5, 100, 170])
        ns = np.array([0, 1, 1, 5, 10, 170, 200, 200, 20, 20, 20, 20, 500, 1000, 1000, 200, 200, 10, 200, 300])
        ps = np.array([0.5, 0.5, 0.5, 0.3, 0.1, 0.5, 0.5, 0.2, 0.0, 1.0, 1e-12, 1 - 1e-12, 0.5, 0.01, 0.9, 0.8, 0.9, 0.5, 0.3, 0.4])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 50, 100])
        outs = np.array([rl.binom.cdf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.cdf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks = np.array([rng.randint(loc, loc + n + 1) for (n, loc) in zip(ns, locs)])
        outs = np.array([rl.binom.cdf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.cdf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1000, 0, 999, 500, 170, 171, 300, 900, 5, 50, 105, 0, 20])
        ns = np.array([1000, 1000, 1000, 1000, 1000, 170, 200, 500, 1000, 1000, 200, 200, 20, 20])
        ps = np.array([1e-6, 1 - 1e-6, 0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.9, 0.01, 0.2, 0.3, 0.0, 1.0])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -30, 50, 0, 0])
        outs = np.array([rl.binom.cdf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.cdf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(k, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(5, 10, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.cdf(0, n, 0.5)
 
    def test_08(self):
        with pytest.raises(Exception):
            rl.binom.cdf(20, 10, 0.5, loc=5)

#-----------------------------------------------------------------------------#
# ---- BINOM.SF(k, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomSF:
    def test_01(self):
        ks = np.array([0, 0, 1, 2, 3, 170, 171, 50, 0, 20, 10, 10, 300, 5, 900, 171, 171, 5, 100, 170])
        ns = np.array([0, 1, 1, 5, 10, 170, 200, 200, 20, 20, 20, 20, 500, 1000, 1000, 200, 200, 10, 200, 300])
        ps = np.array([0.5, 0.5, 0.5, 0.3, 0.1, 0.5, 0.5, 0.2, 0.0, 1.0, 1e-12, 1 - 1e-12, 0.5, 0.01, 0.9, 0.8, 0.9, 0.5, 0.3, 0.4])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 50, 100])
        outs = np.array([rl.binom.sf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.sf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-500, 500, 1000)
        ks = np.array([rng.randint(loc, loc + n + 1) for (n, loc) in zip(ns, locs)])
        outs = np.array([rl.binom.sf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.sf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1, 1000, 0, 999, 500, 170, 171, 300, 900, 5, 50, 105, 0, 20])
        ns = np.array([1000, 1000, 1000, 1000, 1000, 1000, 170, 200, 500, 1000, 1000, 200, 200, 20, 20])
        ps = np.array([0.5, 1e-4, 1 - 1e-6, 0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.9, 0.01, 0.2, 0.3, 0.0, 1.0])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -30, 50, 0, 0])
        outs = np.array([rl.binom.sf(int(k), int(n), p, int(loc)) for (k, n, p, loc) in zip(ks, ns, ps, locs)])
        refs = sc.binom.sf(ks, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(k, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(5, 10, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.sf(0, n, 0.5)
 
    def test_08(self):
        with pytest.raises(Exception):
            rl.binom.sf(20, 10, 0.5, loc=5)

#-----------------------------------------------------------------------------#
# ---- BINOM.PPF(q, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomPPF:
    def test_01(self):
        qs = np.array([0.8125, 0.8125, 1.0, 0.5, 0.5, 0.5, 0.5, 0.75, 0.123456789, 0.999999, 0.000001, 0.8125])
        ns = np.array([5, 5, 20, 20, 20, 20, 20, 20, 50, 100, 100, 5])
        ps = np.array([0.5, 0.5, 0.3, 0.0, 1.0, 0.0, 1.0, 0.75, 0.33, 0.2, 0.2, 0.5])
        locs = np.array([0, 1, 0, 0, 0, 5, 5, 0, 0, 0, 0, 10])
        outs = np.array([rl.binom.ppf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.ppf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        qs = rng.uniform(0.000001, 0.999999, 1000)
        ns = rng.randint(1, 300, 1000)
        ps = rng.uniform(0.05, 0.95, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.ppf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.ppf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([1e-12, 1 - 1e-12, 0.5, 0.999999, 0.000001, 0.123456789, 1.0, 0.75])
        ns = np.array([1000, 1000, 1000, 100, 100, 500, 20, 1000])
        ps = np.array([1e-6, 1 - 1e-6, 0.5, 0.2, 0.2, 0.33, 0.3, 0.9])
        locs = np.array([0, 0, 0, 0, 0, 0, 0, -50])
        outs = np.array([rl.binom.ppf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.ppf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.binom.ppf(0.0, 20, 0.3, 0) == 0
        assert rl.binom.ppf(0.0, 20, 0.3, 7) == 7
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(q, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(0.5, 10, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(0.5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.ppf(0.5, n, 0.5)

class TestBinomISF:
    def test_01(self):
        qs = np.array([0.8125, 0.8125, 0.5, 0.5, 0.5, 0.5, 0.75, 0.123456789, 0.999999, 0.000001, 0.8125])
        ns = np.array([5, 5, 20, 20, 20, 20, 20, 50, 100, 100, 5])
        ps = np.array([0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.75, 0.33, 0.2, 0.2, 0.5])
        locs = np.array([0, 1, 0, 0, 5, 5, 0, 0, 0, 0, 10])
        outs = np.array([rl.binom.isf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.isf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.binom.isf(1.0, 20, 0.3, 0) == 0.0
 
    def test_02(self):
        rng = np.random.RandomState(123)
        qs = rng.uniform(0.000001, 0.999999, 1000)
        ns = rng.randint(1, 300, 1000)
        ps = rng.uniform(0.05, 0.95, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.isf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.isf(qs, ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([1e-12, 1 - 1e-12, 0.5, 0.999999, 0.000001, 0.123456789, 0.75, 0.0, 0.0])
        ns = np.array([1000, 1000, 1000, 100, 100, 500, 1000, 20, 20])
        ps = np.array([1e-6, 1 - 1e-6, 0.5, 0.2, 0.2, 0.33, 0.9, 0.3, 0.3])
        locs = np.array([0, 0, 0, 0, 0, 0, -50, 0, 7])
        outs = np.array([rl.binom.isf(q, int(n), p, int(loc)) for (q, n, p, loc) in zip(qs, ns, ps, locs)])
        refs = sc.binom.isf(qs, ns, ps, locs)
        assert np.all(outs == refs)
        assert rl.binom.isf(1.0, 20, 0.3, 0) == 0
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(q, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(0.5, 10, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(0.5, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.isf(0.5, n, 0.5)

#-----------------------------------------------------------------------------#
# ---- BINOM.MEDIAN(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomMedian:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.median(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.median(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 500, 1000)
        ps = rng.uniform(0.001, 0.999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.median(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.median(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 3, 7, 9, 11, 14])
        ps = np.array([0.0, 1.0, 1e-6, 1 - 1e-6, 0.5, 0.333, 0.25, 0.25, 0.1, 0.25, 0.2])
        locs = np.array([0, 0, 0, 0, 0, 7, 0, 0, 0, -4, 9])
        outs = np.array([rl.binom.median(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.median(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.median(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.median(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.median(n, 0.5)

#-----------------------------------------------------------------------------#
# ---- BINOM.MEAN(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomMean:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.mean(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.mean(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.mean(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.mean(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 1])
        ps = np.array([0.0, 1.0, 1e-6, 0.9999, 0.5, 0.333, 0.5])
        locs = np.array([0, 0, 0, 0, 0, -30, 7])
        outs = np.array([rl.binom.mean(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.mean(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.mean(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.mean(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.mean(n, 0.5)

#-----------------------------------------------------------------------------#
# ---- BINOM.VAR(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomVar:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.var(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.var(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.var(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.var(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 1])
        ps = np.array([0.0, 1.0, 1e-6, 0.9999, 0.5, 0.333, 0.5])
        locs = np.array([0, 0, 0, 0, 0, -30, 7])
        outs = np.array([rl.binom.var(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.var(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.var(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.var(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.var(n, 0.5)

#-----------------------------------------------------------------------------#
# ---- BINOM.STD(n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomStd:
    def test_01(self):
        ns = np.array([21, 20, 21, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.5, 0.5, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 5, 0, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        outs = np.array([rl.binom.std(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.std(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng = np.random.RandomState(123)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.0001, 0.9999, 1000)
        locs = rng.randint(-100, 100, 1000)
        outs = np.array([rl.binom.std(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.std(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ns = np.array([1000, 1000, 1000, 1000, 1000, 500, 1])
        ps = np.array([0.0, 1.0, 1e-6, 0.9999, 0.5, 0.333, 0.5])
        locs = np.array([0, 0, 0, 0, 0, -30, 7])
        outs = np.array([rl.binom.std(int(n), p, int(loc)) for (n, p, loc) in zip(ns, ps, locs)])
        refs = sc.binom.std(ns, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.std(10, p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.std(10, 0.5, loc)
 
    def test_06(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.std(n, 0.5)

#-----------------------------------------------------------------------------#
# ---- BINOM.INTERVAL(confidence, n, p, loc)
#-----------------------------------------------------------------------------#
class TestBinomInterval:
    def test_01(self):
        confs = np.array([0.95, 0.90, 0.80, 0.95, 0.90, 0.99, 0.99, 0.95, 0.95, 0.90, 0.95, 0.95, 0.95])
        ns = np.array([20, 20, 5, 20, 20, 20, 20, 20, 20, 20, 50, 100, 5])
        ps = np.array([0.1, 0.75, 0.5, 0.1, 0.75, 0.0, 1.0, 0.0, 1.0, 0.3, 0.33, 0.2, 0.5])
        locs = np.array([0, 0, 0, 5, 10, 0, 0, 5, 5, 0, 0, 0, 10])
        assert all(
            rl.binom.interval(float(c), int(n), p, int(loc)) == sc.binom.interval(c, n, p, loc)
            for (c, n, p, loc) in zip(confs, ns, ps, locs)
        )
 
    def test_02(self):
        rng = np.random.RandomState(123)
        confs = rng.uniform(0.00001, 0.99999, 1000)
        ns = rng.randint(1, 1000, 1000)
        ps = rng.uniform(0.00001, 0.99999, 1000)
        locs = rng.randint(-100, 100, 1000)
        assert all(
            rl.binom.interval(float(c), int(n), p, int(loc)) == sc.binom.interval(c, n, p, loc)
            for (c, n, p, loc) in zip(confs, ns, ps, locs)
        )
 
    def test_03(self):
        confs = np.array([0.80, 0.99, 0.95, 0.90, 0.80, 0.99, 0.95])
        ns = np.array([1000, 1000, 1000, 500, 20, 20, 5])
        ps = np.array([1e-6, 1 - 1e-6, 0.5, 0.333, 0.0, 1.0, 0.5])
        locs = np.array([0, 0, 0, -30, 5, 5, 10])
        assert all(
            rl.binom.interval(float(c), int(n), p, int(loc)) == sc.binom.interval(c, n, p, loc)
            for (c, n, p, loc) in zip(confs, ns, ps, locs)
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(conf, 10, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(0.95, 10, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(0.95, 10, 0.5, loc)
 
    def test_07(self):
        for n in [-1, -0.1, 1.5, "abc", float('inf'), float('nan')]:
            with pytest.raises(Exception):
                rl.binom.interval(0.95, n, 0.5)
