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
class TestBernoulliExamples:
    def test_rvs(self):
        assert rl.bernoulli.rvs(0.3, 0, 5, 123).to_list() == [0, 0, 1, 1, 0]
        assert rl.bernoulli.rvs(1.0, 5, 3).to_list() == [6, 6, 6]
        assert rl.bernoulli.rvs(0.0, -2, 4).to_list() == [-2, -2, -2, -2]

    def test_pmf(self):
        assert rl.bernoulli.pmf(0, 0.3, 0) == 0.7
        assert rl.bernoulli.pmf(1, 0.3, 0) == 0.3
        assert rl.bernoulli.pmf(5, 0.8, 5) == 0.19999999999999996

    def test_cdf(self):
        assert rl.bernoulli.cdf(0, 0.3) == 0.7
        assert rl.bernoulli.cdf(-1, 0.3) == 0.0
        assert rl.bernoulli.cdf(5, 0.3, 5) == 0.7

    def test_sf(self):
        assert rl.bernoulli.sf(-1, 0.3) == 1.0
        assert rl.bernoulli.sf(0, 0.3) == 0.3
        assert rl.bernoulli.sf(1, 0.3) == 0.0

    def test_ppf(self):
        assert rl.bernoulli.ppf(0.2, 0.3) == 0
        assert rl.bernoulli.ppf(0.8, 0.3) == 1
        assert rl.bernoulli.ppf(0.5, 0.7, loc = 5) == 6
        
    def test_isf(self):
        assert rl.bernoulli.isf(0.2, 0.3) == 1
        assert rl.bernoulli.isf(0.8, 0.3) == 0
        assert rl.bernoulli.isf(0.5, 0.7, loc = 5) == 6

    def test_median(self):
        assert rl.bernoulli.median(0.25) == 0
        assert rl.bernoulli.median(0.75) == 1
        assert rl.bernoulli.median(0.75, 10) == 11

    def test_mean(self):
        assert rl.bernoulli.mean(0.0) == 0.0
        assert rl.bernoulli.mean(0.7) == 0.7
        assert rl.bernoulli.mean(0.7, loc = 2) == 2.7

    def test_var(self):
        assert rl.bernoulli.var(0.5) == 0.25
        assert rl.bernoulli.var(0.8) == 0.15999999999999998
        assert rl.bernoulli.var(0.8, loc = 3) == 0.15999999999999998

    def test_std(self):
        assert rl.bernoulli.std(0.5) == 0.5
        assert rl.bernoulli.std(0.75) == 0.4330127018922193
        assert rl.bernoulli.std(0.75, loc = 3) == 0.4330127018922193

    def test_interval(self):
        assert rl.bernoulli.interval(0.95, 0.1) == (0, 1)
        assert rl.bernoulli.interval(0.90, 0.75) == (0, 1)
        assert rl.bernoulli.interval(0.80, 0.5, 5) == (5, 6)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.RVS(p, loc, size, random_state)
# --------------------------------------------------------------------------- #
class TestBernoulliRVS:
    def test_01(self):
        params = [
            (0.3, 0,   5,      123),
            (0.7, 0,   10,     999),
            (0.5, 5,   20,     42),
            (0.5, -5,  20,     42),
            (0.3, 0,   100000, 123),
            (0.0, 0,   10,     123),
            (1.0, 0,   10,     123),
            (0.0, 5,   10,     123),
            (1.0, 5,   10,     123),
        ]
        for p, loc, size, seed in params:
            out = rl.bernoulli.rvs(p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, np.integer) for x in out)
            assert all(x in (loc, loc + 1) for x in out)
            if p == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + 1))
 
    def test_02(self):
        rng   = np.random.RandomState(11)
        ps    = rng.uniform(0.01, 0.99, 10)
        locs  = rng.randint(-100, 100, 10)
        seeds = rng.randint(0, 1_000_000, 10)
        n = 100000
 
        for p, loc, seed in zip(ps, locs, seeds):
            out1 = rl.bernoulli.rvs(p, int(loc), 50, int(seed)).to_numpy()
            out2 = rl.bernoulli.rvs(p, int(loc), 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)

        for p, loc, seed in zip(ps, locs, seeds):
            samples = rl.bernoulli.rvs(p, int(loc), n, int(seed)).to_numpy()
            assert abs(samples.mean() - (loc + p)) < 2e-2
            assert abs(samples.var() - p * (1 - p)) < 2e-2
 
    def test_03(self):
        params = [
            (1e-12,     0,        1000,   123),
            (1 - 1e-12, 0,        1000,   123),
            (0.5,       10**9,    1000,   123),
            (0.5,       -10**9,   1000,   123),
            (0.0,       10**9,    100,    123),
            (1.0,       10**9,    100,    123),
            (0.5,       0,        500000, 123),
        ]
        for p, loc, size, seed in params:
            out = rl.bernoulli.rvs(p, loc, size, seed).to_numpy()
            assert len(out) == size
            assert all(x in (loc, loc + 1) for x in out)
            if p == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            if p == 1.0:
                assert np.array_equal(out, np.full(size, loc + 1))
 
    def test_04(self):
        for p in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(p, 0, 5)
 
    def test_05(self):
        for loc in ["abc"]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(0.5, loc, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(0.5, 0, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.bernoulli.rvs(0.5, 0, 5, random_state)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.PMF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliPMF:
    def test_01(self):
        ks = np.array([0, 1, 5])
        ps = np.array([0.5, 0.5, 0.3])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.pmf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.pmf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        ks = np.random.RandomState(42).randint(0, 1000, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.pmf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.pmf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        ks = np.array([0, 1, 0, 1, 0, 1, 1, 0, 2])
        ps = np.array([0, 0, 1, 1, 0.5, 0.5, 0.0001, 0.9999, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for k in ks:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.pmf(k, p, loc))
                    refs = np.append(refs, sc.bernoulli.pmf(k, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.pmf(k, 0.5)

    def test_05(self):
        for p in [-0.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.pmf(0, p)

    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.pmf(0, 0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.CDF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliCDF:
    def test_01(self):
        ks = np.array([0, 1, 5])
        ps = np.array([0.5, 0.5, 0.3])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.cdf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.cdf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ks = np.random.RandomState(42).randint(0, 1000, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.cdf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.cdf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1, 0, 1, 0, 1, 1, 0, 2])
        ps = np.array([0, 0, 1, 1, 0.5, 0.5, 0.0001, 0.9999, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for k in ks:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.cdf(k, p, loc))
                    refs = np.append(refs, sc.bernoulli.cdf(k, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.cdf(k, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.cdf(0, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.cdf(0, 0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.SF(k, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliSF:
    def test_01(self):
        ks = np.array([0, 1, 5])
        ps = np.array([0.5, 0.5, 0.3])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.sf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.sf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ks = np.random.RandomState(42).randint(0, 1000, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.sf(k, p, loc) for (k, p, loc) in zip(ks, ps, locs)])
        refs = sc.bernoulli.sf(ks, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ks = np.array([0, 1, 0, 1, 0, 1, 1, 0, 2])
        ps = np.array([0, 0, 1, 1, 0.5, 0.5, 0.0001, 0.9999, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for k in ks:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.sf(k, p, loc))
                    refs = np.append(refs, sc.bernoulli.sf(k, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for k in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.sf(k, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.sf(0, p)
 
    def test_06(self):
        for loc in [-0.1, 1.5, 0.02, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.sf(0, 0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.PPF(q, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliPPF:
    def test_01(self):
        qs = np.array([0.25, 0.75, 0.75])
        ps = np.array([0.5, 0.5, 0.5])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.ppf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.ppf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        qs = np.random.RandomState(7).uniform(0.000001, 0.999999, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.ppf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.ppf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([1e-12, 0.3, 0.7, 1 - 1e-12, 0.5])
        ps = np.array([0.0001, 0.5, 0.9999])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for q in qs:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.ppf(q, p, loc))
                    refs = np.append(refs, sc.bernoulli.ppf(q, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.bernoulli.ppf(1.0, 0.0) == 0
        assert rl.bernoulli.ppf(1.0, 0.0, -5) == -5
 
    def test_04(self):
        for q in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.ppf(q, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.ppf(0.5, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.ppf(0.5, 0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.ISF(q, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliISF:
    def test_01(self):
        qs = np.array([0.25, 0.75, 0.25])
        ps = np.array([0.5, 0.5, 0.5])
        locs = np.array([0, 0, 5])
        outs = np.array([rl.bernoulli.isf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.isf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        qs = np.random.RandomState(7).uniform(0.000001, 0.999999, 1000)
        ps = np.random.RandomState(101).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.isf(q, p, loc) for (q, p, loc) in zip(qs, ps, locs)])
        refs = sc.bernoulli.isf(qs, ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs = np.array([0.0, 1e-12, 0.3, 0.7, 1 - 1e-12, 1e-12, 0.5])
        ps = np.array([1e-12, 0.0001, 0.5, 0.9999, 1.0])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for q in qs:
            for p in ps:
                for loc in locs:
                    outs = np.append(outs, rl.bernoulli.isf(q, p, loc))
                    refs = np.append(refs, sc.bernoulli.isf(q, p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        for q in [1e-12, 0.5, 1 - 1e-12]:
            for loc in locs:
                assert rl.bernoulli.isf(q, 0.0, loc) == sc.bernoulli.isf(q, 0.0, loc)
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.isf(q, 0.5)
 
    def test_05(self):
        for p in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.isf(0.5, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.isf(0.5, 0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.MEDIAN(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliMedian:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.median(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.median(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(202).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.median(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.median(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.median(p, loc))
                refs = np.append(refs, sc.bernoulli.median(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.median(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.median(0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.MEAN(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliMean:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.mean(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.mean(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(303).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.mean(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.mean(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.mean(p, loc))
                refs = np.append(refs, sc.bernoulli.mean(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.mean(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.mean(0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.VAR(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliVar:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.var(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.var(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(404).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(505).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.var(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.var(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.var(p, loc))
                refs = np.append(refs, sc.bernoulli.var(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.var(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.var(0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.STD(p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliStd:
    def test_01(self):
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        outs = np.array([rl.bernoulli.std(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.std(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        ps = np.random.RandomState(606).uniform(0.000001, 0.999999, 1000)
        locs = np.random.RandomState(707).randint(-1000, 1000, 1000)
        outs = np.array([rl.bernoulli.std(p, loc) for (p, loc) in zip(ps, locs)])
        refs = sc.bernoulli.std(ps, locs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        ps = np.array([0, 1, 0.0001, 0.9999, 0.5, 0.1234])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        outs = np.array([])
        refs = np.array([])
        for p in ps:
            for loc in locs:
                outs = np.append(outs, rl.bernoulli.std(p, loc))
                refs = np.append(refs, sc.bernoulli.std(p, loc))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.std(p)
 
    def test_05(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.std(0.5, loc)

# --------------------------------------------------------------------------- #
# ---- BERNOULLI.INTERVAL(confidence, p, loc)
# --------------------------------------------------------------------------- #
class TestBernoulliInterval:
    def test_01(self):
        confs = np.array([0.95, 0.95])
        ps = np.array([0.3, 0.3])
        locs = np.array([0, 5])
        assert all(
            rl.bernoulli.interval(conf, p, loc) == sc.bernoulli.interval(conf, p, loc)
            for (conf, p, loc) in zip(confs, ps, locs)
        )
 
    def test_02(self):
        confs = np.random.RandomState(808).uniform(0.00001, 0.99999, 1000)
        ps = np.random.RandomState(909).uniform(0.00001, 0.99999, 1000)
        locs = np.random.RandomState(404).randint(-1000, 1000, 1000)
        assert all(
            rl.bernoulli.interval(conf, p, loc) == sc.bernoulli.interval(conf, p, loc)
            for (conf, p, loc) in zip(confs, ps, locs)
        )
 
    def test_03(self):
        confs = np.array([0.80, 0.90, 0.95, 0.99])
        ps = np.array([0.0001, 0.5, 0.9999])
        locs = np.random.RandomState(404).randint(-1000, 1000, 100)
        assert all(
            rl.bernoulli.interval(conf, p, loc) == sc.bernoulli.interval(conf, p, loc)
            for conf in confs
            for p in ps
            for loc in locs
        )
 
    def test_04(self):
        for conf in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.interval(conf, 0.5)
 
    def test_05(self):
        for p in [-0.1, 1.1, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.interval(0.95, p)
 
    def test_06(self):
        for loc in ["abc", -0.1, 1.5, float('inf'), float('nan')]:
            with pytest.raises(Exception):
                assert rl.bernoulli.interval(0.95, 0.5, loc)
