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
class TestExponExamples:
    def test_rvs(self):
        assert rl.expon.rvs(0, 1, 5, 123).to_list() == [2.7938613732359556, 0.813505434786042, 0.5854391226485987, 0.09099264060173368, 1.6999775197620859]
        assert rl.expon.rvs(1, random_state = 123).to_list() == [3.7938613732359556]
        assert rl.expon.rvs(0, 2, random_state = 123).to_list() == [5.587722746471911]

    def test_pdf(self):
        assert rl.expon.pdf(1.0) == 0.36787944117144233
        assert rl.expon.pdf(2.0, 0.0, 3.0) == 0.17113903967753066
        assert rl.expon.pdf(7.5, 2.5, 4.0) == 0.07162619921504752

    def test_cdf(self):
        assert rl.expon.cdf(1.0) == 0.6321205588285577
        assert rl.expon.cdf(2.0, 0.0, 3.0) == 0.486582880967408
        assert rl.expon.cdf(7.5, 2.5, 4.0) == 0.7134952031398099

    def test_sf(self):
        assert rl.expon.sf(1.0) == 0.36787944117144233
        assert rl.expon.sf(2.0, 0.0, 3.0) == 0.513417119032592
        assert rl.expon.sf(7.5, 2.5, 4.0) == 0.2865047968601901

    def test_ppf(self):
        assert rl.expon.ppf(0.5) == 0.6931471805599453
        assert rl.expon.ppf(0.486582880967408, 0.0, 3.0) == 2.0
        assert rl.expon.ppf(0.95, 2.5, 4.0) == 14.48292909421596

    def test_isf(self):
        assert rl.expon.isf(0.5) == 0.6931471805599453
        assert rl.expon.isf(0.513417119032592, 0.0, 3.0) == 2.0
        assert rl.expon.isf(0.05, 2.5, 4.0) == 14.482929094215963

#-----------------------------------------------------------------------------#
# ---- EXPON.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestExponRVS:
    def test_01(self):
        params = [
            (0.0,    1.0,  3,    123),
            (5.0,    2.0,  100,  42),
            (-2.0,   1.0,  5000, 123),
            (3.0,    2.0,  5000, 123),
            (1000.0, 10.0, 5000, 123),
            (20.0,   4.0,  2000, 123),
            (0.0,    0.0,  10,   123),
            (10.0,   0.0,  10,   123),
            (2.0,    0.0,  10,   123),
        ]
        for loc, scale, size, seed in params:
            out = rl.expon.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all(out >= loc)
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for loc, scale, seed in zip(locs, scales, seeds):
            out1 = rl.expon.rvs(loc, scale, 50, int(seed)).to_numpy()
            out2 = rl.expon.rvs(loc, scale, 50, int(seed)).to_numpy()
            assert np.array_equal(out1, out2)
 
        for loc, scale, seed in zip(locs, scales, seeds):
            samples = np.array(rl.expon.rvs(loc, scale, n, int(seed)))
            var     = scale ** 2
            mu4     = 9 * var ** 2
            se_mean = scale / np.sqrt(n)
            se_var  = np.sqrt(max(mu4 - var ** 2, 0.0) / n)
            assert abs(samples.mean() - (loc + scale)) < 6 * se_mean
            assert abs(samples.var() - var) < 6 * se_var
 
    def test_03(self):
        params = [
            (1e10,  1.0,     1000,   123),
            (-1e10, 1.0,     1000,   123),
            (0.0,   1e-6,    1000,   123),
            (0.0,   1e6,     1000,   123),
            (1e6,   1e3,     1000,   123),
            (1e10,  0.0,     100,    123),
            (0.0,   1.0,     200000, 123),
        ]
        for loc, scale, size, seed in params:
            out = rl.expon.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(loc, 1, 5)
 
    def test_05(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, scale, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, 1, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.expon.rvs(0, 1, 5, random_state)

#-----------------------------------------------------------------------------#
# ---- EXPON.PDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponPDF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, 2.0, 7.5, 0.5, 3.0, -1.0, 0.0, 5.0, 5.0, 10.0, 0.0,   0.0,  0.0, 100.0, 2.5e-98, 1.0])
        locs   = np.array([0.0, 0.0, 0.0, 2.5, 0.0, 0.0,  0.0, 5.0, 5.0, 5.0, -5.0, 0.0,   0.0,  0.0,   0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 3.0, 4.0, 0.5, 2.0,  1.0, 1.0, 1.0, 2.0,  3.0, 100.0, 0.01, 1e6,   1.0, 1e-100, float('inf')])
        outs = np.array([rl.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.pdf(7.367e-321, 0.0, 1e-323) == pytest.approx(0.1732403644032788, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.pdf(7.46e-318, 0, 1e-320) == pytest.approx(0.0001029612021848786, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.pdf(7.45e-298, 0, 1e-300) == pytest.approx(2.8223507304719374e-24, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.pdf(7.5, 2.5, 4.0) == pytest.approx(0.07162619921504752, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        rng    = np.random.RandomState(2024)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 100.0, 1000)
        xs     = locs + rng.uniform(0.0, 50.0, 1000) * scales
        outs = np.array([rl.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = np.array([sc.expon.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs > 0.0)

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.pdf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.pdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.pdf(0.0, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- EXPON.CDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponCDF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, 2.0, 7.5, 0.5, 3.0, -1.0, 0.0, 5.0, 5.0, 10.0, 0.0,   0.0,  0.0, 100.0, 2.5e-98, 1.0])
        locs   = np.array([0.0, 0.0, 0.0, 2.5, 0.0, 0.0,  0.0, 5.0, 5.0, 5.0, -5.0, 0.0,   0.0,  0.0,   0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 3.0, 4.0, 0.5, 2.0,  1.0, 1.0, 1.0, 2.0,  3.0, 100.0, 0.01, 1e6,   1.0, 1e-100, float('inf')])
        outs = np.array([rl.expon.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.cdf(1.0) == pytest.approx(0.6321205588285577, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.cdf(2.0, 0.0, 3.0) == pytest.approx(0.486582880967408, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
        assert rl.expon.cdf(7.5, 2.5, 4.0) == pytest.approx(0.7134952031398099, abs=abs_thresh, rel=rel_thresh) # Value returned from mpmath
 
    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([1e-17, 1e-10, 1e-5, 1e-300, 700.0, 40.0, 1e-8, 2.5e-98, 1e-320, 0.0, -1e10, 0.0, -5.0, 2.0,          1.0])
        locs   = np.array([  0.0,   0.0,  0.0,    0.0,   0.0,  0.0,  0.0,     0.0,    0.0, 0.0,   0.0, 0.0,  0.0, 5.0,          0.0])
        scales = np.array([  1.0,   1.0,  1.0,    1.0,   1.0,  1.0, 1e-8,  1e-100, 1e-323, 1e6,   1.0, 1.0,  1.0, 1.0, float('inf')])
        outs = np.array([rl.expon.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.cdf(1e300, 0.0, 1e-300) == 1.0
        assert rl.expon.cdf(5e-324) == pytest.approx(4.940656458412465e-324, abs=abs_thresh, rel=rel_thresh)
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.cdf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.cdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.cdf(0.0, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- EXPON.SF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponSF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, 2.0, 7.5, 0.5, 3.0, -1.0, 0.0, 5.0, 5.0, 10.0, 0.0,   0.0,  0.0, 100.0, 2.5e-98, 1.0])
        locs   = np.array([0.0, 0.0, 0.0, 2.5, 0.0, 0.0,  0.0, 5.0, 5.0, 5.0, -5.0, 0.0,   0.0,  0.0,   0.0, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 3.0, 4.0, 0.5, 2.0,  1.0, 1.0, 1.0, 2.0,  3.0, 100.0, 0.01, 1e6,   1.0, 1e-100, float('inf')])
        outs = np.array([rl.expon.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs     = np.array([1e-17, 1e-10, 1e-5, 1e-300, 700.0, 40.0, 1e-8, 2.5e-98, 1e-320, 0.0, -1e10, 0.0, -5.0, 2.0,          1.0, 100, 5e-324])
        locs   = np.array([  0.0,   0.0,  0.0,    0.0,   0.0,  0.0,  0.0,     0.0,    0.0, 0.0,   0.0, 0.0,  0.0, 5.0,          0.0, 0.0,    0.0])
        scales = np.array([  1.0,   1.0,  1.0,    1.0,   1.0,  1.0, 1e-8,  1e-100, 1e-323, 1e6,   1.0, 1.0,  1.0, 1.0, float('inf'), 1.0,    1.0])
        outs = np.array([rl.expon.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.expon.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.sf(1e300, 0.0, 1e-300) == 0.0

    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.sf(x, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.sf(0.0, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.sf(0.0, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- EXPON.PPF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponPPF:
    def test_01(self):
        qs     = np.array([0.5, 0.6321205588285577, 0.486582880967408, 0.7134952031398099, 0.25, 0.75, 0.95, 0.99, 0.5,  0.5, 0.5, 0.001, 0.9999, 0.0001,   0.5,  0.5,     0.5, 0.95])
        locs   = np.array([0.0,                0.0,              0.0,                 2.5,  0.0,  0.0,  0.0,  0.0, 5.0, -5.0, 0.0,   0.0,    0.0,    0.0, 100.0,  0.0, -1000.0,  2.5])
        scales = np.array([1.0,                1.0,              3.0,                 4.0,  1.0,  1.0,  1.0,  1.0, 1.0,  2.0, 3.0,   1.0,    1.0,    1.0,  10.0, 1e-6,     1e6,  4.0])
        outs = np.array([rl.expon.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        
    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs >= locs)
 
    def test_03(self):
        qs     = np.array([0.0, 1.0, 1e-17, 1e-10, 1e-300, 0.99999, 0.00001,  0.5,  0.5,    0.5, 5e-324, 1e-300, 0.9999999999999999, 0.0])
        locs   = np.array([0.0, 0.0,   0.0,   0.0,    0.0,     0.0,     0.0,  1e6, -1e6,    0.0,    0.0,    0.0,                0.0, 7.0])
        scales = np.array([1.0, 1.0,   1.0,   1.0,    1.0,     1.0,     1.0, 1e-6,  1e6, 1e-300,    1.0,  1e300,                1.0, 2.0])
        outs = np.array([rl.expon.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.ppf(0.5, 0.0, float('inf')) == float('inf')
        assert rl.expon.ppf(0.0, 7.0, float('inf')) == 7.0
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.ppf(q, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.ppf(0.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.ppf(0.5, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- EXPON.ISF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestExponISF:
    def test_01(self):
        qs     = np.array([0.5, 0.36787944117144233, 0.513417119032592, 0.2865047968601901, 0.25, 0.75, 0.05, 0.01, 0.5,  0.5, 0.5, 0.999, 0.0001, 0.9999,   0.5,  0.5,     0.5, 0.05])
        locs   = np.array([0.0,                 0.0,              0.0,                 2.5,  0.0,  0.0,  0.0,  0.0, 5.0, -5.0, 0.0,   0.0,    0.0,    0.0, 100.0,  0.0, -1000.0,  2.5])
        scales = np.array([1.0,                 1.0,              3.0,                 4.0,  1.0,  1.0,  1.0,  1.0, 1.0,  2.0, 3.0,   1.0,    1.0,    1.0,  10.0, 1e-6,     1e6,  4.0])
        outs = np.array([rl.expon.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        rng    = np.random.RandomState(404)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.expon.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs >= locs)

    def test_03(self):
        qs     = np.array([1e-17, 1e-10, 1e-300, 0.99999, 0.00001,  0.5,  0.5,    0.5, 5e-324, 1e-300, 0.9999999999999999, 1e-12, 1.0, 1.0])
        locs   = np.array([  0.0,   0.0,    0.0,     0.0,     0.0,  1e6, -1e6,    0.0,    0.0,    0.0,                0.0,   7.0, 0.0, 7.0])
        scales = np.array([  1.0,   1.0,    1.0,     1.0,     1.0, 1e-6,  1e6, 1e-300,    1.0,  1e300,                1.0,   2.0, 1.0, 2.0])
        outs = np.array([rl.expon.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.expon.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.expon.isf(0.0) == float('inf')
        assert rl.expon.isf(0.5, 0.0, float('inf')) == float('inf')
        assert rl.expon.isf(1.0, 7.0, float('inf')) == 7.0

    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc", None, [1.0], complex(1, 1)]:
            with pytest.raises(Exception):
                rl.expon.isf(q, 0.0, 1.0)

    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.isf(0.5, loc, 1.0)

    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.expon.isf(0.5, 0.0, scale)
