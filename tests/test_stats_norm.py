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
class TestNormExamples:
    def test_rvs(self):
        assert rl.norm.rvs(0, 1, 5, 123).to_list() == [1.8626044811332674, 0.9571388467500473, 0.6405392791172208, 0.08978668681853083, -1.0720382755177271]
        assert rl.norm.rvs(-10, 1, random_state = 123).to_list() == [-8.137395518866732]
        assert rl.norm.rvs(0, 2, random_state = 123).to_list() == [3.7252089622665348]

    def test_pdf(self):
        assert rl.norm.pdf(0.0, 0.0, 1.0) == 0.3989422804014327
        assert rl.norm.pdf(1.0, 0.0, 1.0) == 0.24197072451914337
        assert rl.norm.pdf(0.0, 0.0, 0.5) == 0.7978845608028654
 
    def test_cdf(self):
        assert rl.norm.cdf(0) == 0.5
        assert rl.norm.cdf(1) == 0.8413447460685429
        assert rl.norm.cdf(0, 0, 0.5) == 0.5
 
    def test_sf(self):
        assert rl.norm.sf(0) == 0.5
        assert rl.norm.sf(1) == 0.15865525393145705
        assert rl.norm.sf(0, 0, 0.5) == 0.5
 
    def test_ppf(self):
        assert rl.norm.ppf(0.5) == 0.0
        assert rl.norm.ppf(0.8413447460685429) == 1.0
        assert rl.norm.ppf(0.5, 0, 0.5) == 0.0

    def test_isf(self):
        assert rl.norm.isf(0.975) == -1.9599639845400538
        assert rl.norm.isf(0.025) == 1.9599639845400543
        assert rl.norm.isf(0.1, 5.0, 2.0) == 7.563103131089201
 
    def test_median(self):
        assert rl.norm.median(0.0, 1.0) == 0.0
        assert rl.norm.median(2.0, 0.5) == 2.0
        assert rl.norm.median(3.5, 1.2) == 3.5
 
    def test_mean(self):
        assert rl.norm.mean(0.0, 1.0) == 0.0
        assert rl.norm.mean(2.0, 0.5) == 2.0
        assert rl.norm.mean(3.5, 1.2) == 3.5
 
    def test_var(self):
        assert rl.norm.var(0.0, 1.0) == 1.0
        assert rl.norm.var(2.0, 0.5) == 0.25
        assert rl.norm.var(3.5, 1.2) == 1.44
 
    def test_std(self):
        assert rl.norm.std(0.0, 1.0) == 1.0
        assert rl.norm.std(2.0, 0.5) == 0.5
        assert rl.norm.std(3.5, 1.2) == 1.2
 
    def test_interval(self):
        assert rl.norm.interval(0.95, 0.0, 1.0) == (-1.9599639845400538, 1.9599639845400538)
        assert rl.norm.interval(0.99, 5.0, 2.0) == (-0.15165860709779988, 10.1516586070978)
        assert rl.norm.interval(0.27, 3.0, 0.5) == (2.827437234264764, 3.172562765735236)

#-----------------------------------------------------------------------------#
# ---- NORM.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestNormRVS:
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
            out = rl.norm.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert all(isinstance(x, float) for x in out)
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
            else:
                assert np.all((out >= loc - 6 * scale) & (out <= loc + 6 * scale))
 
    def test_02(self):
        rng    = np.random.RandomState(11)
        locs   = rng.uniform(-50.0, 50.0, 10)
        scales = rng.uniform(0.5,  20.0, 10)
        seeds  = rng.randint(0, 1_000_000, 10)
        n = 50000
 
        for loc, scale, seed in zip(locs, scales, seeds):
            out1 = rl.norm.rvs(loc, scale, 50, int(seed))
            out2 = rl.norm.rvs(loc, scale, 50, int(seed))
            assert np.array_equal(out1, out2)
 
        for loc, scale, seed in zip(locs, scales, seeds):
            samples = np.array(rl.norm.rvs(loc, scale, n, int(seed)))
            se_mean = scale / np.sqrt(n)
            se_var  = (scale ** 2) * np.sqrt(2.0 / n)
            assert abs(samples.mean() - loc) < 6 * se_mean
            assert abs(samples.var() - scale ** 2) < 6 * se_var
 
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
            out = rl.norm.rvs(loc, scale, size, seed).to_numpy()
            assert len(out) == size
            assert np.all(np.isfinite(out))
            if scale == 0.0:
                assert np.array_equal(out, np.full(size, loc))
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.rvs(loc, 1, 5)
 
    def test_05(self):
        for scale in [-1.0, -0.5, float('inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.rvs(0, scale, 5)
 
    def test_06(self):
        for size in [0, -1, -5, "abc"]:
            with pytest.raises(Exception):
                rl.norm.rvs(0, 1, size)
 
    def test_07(self):
        for random_state in ["abc", -1, 1.5]:
            with pytest.raises(Exception):
                rl.norm.rvs(0, 1, 5, random_state)

#-----------------------------------------------------------------------------#
# ---- NORM.PDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormPDF:
    def test_01(self):
        xs     = np.array([0.0, 1.0, -1.0, 2.0, 3.0, 6.0, 5.0, 7.0, -3.0, 0.0,  0.0,  0.0, 100.0, -100.0, 1e4, 3.79e-99])
        locs   = np.array([0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 5.0, 5.0, -5.0, 0.0,  0.0,  0.0,   0.0,    0.0, 1e4, 0.0])
        scales = np.array([1.0, 1.0,  1.0, 1.0, 1.0, 1.0, 1.0, 2.0,  2.0, 100.0, 0.01, 1e6,   1.0,    1.0, 1e3, 1e-100])
        outs = np.array([rl.norm.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(42)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([0.0,  1e6, -1e6, 700.0, -700.0, 1e-300, -1e-300, 0.0,  0.0,  1e4,  -1e4])
        locs   = np.array([0.0,  1e6, -1e6,   0.0,    0.0,    0.0,     0.0, 1e6, -1e6,  0.0,   0.0])
        scales = np.array([1e-6, 1e3,  1e3,   1.0,    1.0,    1.0,     1.0, 1e6,  1e6, 1e-3,  1e-3])
        outs = np.array([rl.norm.pdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.pdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.pdf(1e10, 0.0, 1.0) == 0.0
        assert rl.norm.pdf(-1e10, 0.0, 1.0) == 0.0
        assert rl.norm.pdf(0.0, 0.0, float('inf')) == 0.0
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.pdf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.pdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.pdf(0.0, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.CDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormCDF:
    def test_01(self):
        xs     = np.array([0,  1, -1,  0,  1,  2,  0,   0,  1, -1,  10, -10, 100,   1,   1, 1000, -1000,  5,    0,  -5,  38, -38])
        locs   = np.array([0,  0,  0,  1,  1,  0,  0,   0,  0,  0,   0,   0, 100,   0,   0, 1000, -1000, 10,  -10, -10,   0,   0])
        scales = np.array([1,  1,  1,  1,  1,  1,  2, 0.5,  2,  2,   1,   1,  10, 1e-6, 1e6,  100,   100,  2,    1,   2,   1,   1])
        outs = np.array([rl.norm.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(101)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([38.0, -38.0,  1e4, -1e4, 0.0,  0.0, 700.0, -700.0, 1e-300, -1e-300])
        locs   = np.array([ 0.0,   0.0,  0.0,  0.0, 1e6, -1e6,   0.0,    0.0,    0.0,      0.0])
        scales = np.array([ 1.0,   1.0, 1e-3, 1e-3, 1e6,  1e6,   1.0,    1.0,    1.0,      1.0])
        outs = np.array([rl.norm.cdf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.cdf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.cdf(1e10, 0.0, 1.0) == 1.0
        assert rl.norm.cdf(-1e10, 0.0, 1.0) == 0.0
        assert rl.norm.cdf(0.0, 0.0, float('inf')) == 0.5
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.cdf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.cdf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.cdf(0.0, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.SF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormSF:
    def test_01(self):
        xs     = np.array([0,  1, -1,  0,  1,  2,  0,   0,  1, -1,  10, -10, 100,   1,   1, 1000, -1000,  5,    0,  -5,  38, -38])
        locs   = np.array([0,  0,  0,  1,  1,  0,  0,   0,  0,  0,   0,   0, 100,   0,   0, 1000, -1000, 10,  -10, -10,   0,   0])
        scales = np.array([1,  1,  1,  1,  1,  1,  2, 0.5,  2,  2,   1,   1,  10, 1e-6, 1e6,  100,   100,  2,    1,   2,   1,   1])
        outs = np.array([rl.norm.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(202)
        xs     = rng.uniform(-1000.0, 1000.0, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        xs     = np.array([38.0, -38.0,  1e4, -1e4, 0.0,  0.0, 700.0, -700.0, 1e-300, -1e-300])
        locs   = np.array([ 0.0,   0.0,  0.0,  0.0, 1e6, -1e6,   0.0,    0.0,    0.0,      0.0])
        scales = np.array([ 1.0,   1.0, 1e-3, 1e-3, 1e6,  1e6,   1.0,    1.0,    1.0,      1.0])
        outs = np.array([rl.norm.sf(x, loc, scale) for (x, loc, scale) in zip(xs, locs, scales)])
        refs = sc.norm.sf(xs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.sf(1e10, 0.0, 1.0) == 0.0
        assert rl.norm.sf(-1e10, 0.0, 1.0) == 1.0
        assert rl.norm.sf(0.0, 0.0, float('inf')) == 0.5
 
    def test_04(self):
        for x in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.sf(x, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.sf(0.0, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.sf(0.0, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.PPF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormPPF:
    def test_01(self):
        qs     = np.array([0.5, 0.8413447460685429, 0.15865525393145707, 0.5, 0.8413447460685429,
                            0.9772498680518208, 0.5, 0.5, 0.8413447460685429, 0.15865525393145707,
                            0.9999, 0.0001, 0.5, 0.5, 0.5, 0.5, 0.5, 0.15865525393145707, 0.5, 0.15865525393145707])
        locs   = np.array([0,   0,   0,   1,   1,   0,   0,   0,   0,   0,   0,    0, 100,   0,   0, 1000, -1000, 10, -10, -10])
        scales = np.array([1,   1,   1,   1,   1,   1,   2, 0.5,   2,   2,   1,    1,  10, 1e-6, 1e6,  100,   100,  2,   1,   2])
        outs = np.array([rl.norm.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(303)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([0.0, 1.0, 1e-15, 1 - 1e-15, 1e-300, 1 - 1e-300, 0.99999, 0.00001,  0.5,  0.5,  0.5, 0.5, 5e-324, 1 - 1e-16])
        locs   = np.array([0.0, 0.0,   0.0,       0.0,    0.0,        0.0,     0.0,     0.0,  1e6, -1e6,  0.0, 0.0,    0.0,       0.0])
        scales = np.array([1.0, 1.0,   1.0,       1.0,    1.0,        1.0,     1.0,     1.0, 1e-6,  1e6,  1e6, 1e6,    1.0,       1.0])
        outs = np.array([rl.norm.ppf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.ppf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Degenerate scale = +inf pushes each tail to its infinite bound, while the
        # median short-circuit still returns loc (SciPy yields nan here)
        assert rl.norm.ppf(0.3, 0.0, float('inf')) == float('-inf')
        assert rl.norm.ppf(0.7, 0.0, float('inf')) == float('inf')
        assert rl.norm.ppf(0.5, 4.0, float('inf')) == 4.0
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.ppf(q, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.ppf(0.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.ppf(0.5, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.ISF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormISF:
    def test_01(self):
        qs     = np.array([0.5, 0.15865525393145707, 0.8413447460685429, 0.5, 0.15865525393145707,
                            0.022750131948179195, 0.5, 0.5, 0.15865525393145707, 0.8413447460685429,
                            0.0001, 0.9999, 0.5, 0.5, 0.5, 0.5, 0.5, 0.8413447460685429, 0.5, 0.8413447460685429])
        locs   = np.array([0,   0,   0,   1,   1,   0,   0,   0,   0,   0,   0,    0, 100,   0,   0, 1000, -1000, 10, -10, -10])
        scales = np.array([1,   1,   1,   1,   1,   1,   2, 0.5,   2,   2,   1,    1,  10, 1e-6, 1e6,  100,   100,  2,   1,   2])
        outs = np.array([rl.norm.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(909)
        qs     = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        qs     = np.array([0.0, 1.0, 0.0, 1.0, 1e-15, 1 - 1e-15, 1e-300, 1 - 1e-300, 0.99999, 0.00001, 0.5,  0.5,  0.5, 5e-324])
        locs   = np.array([0.0, 0.0, 5.0, 5.0,   0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e6, -1e6, 0.0, 0.0])
        scales = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e-6, 1e6, 1e6, 1.0])
        outs = np.array([rl.norm.isf(q, loc, scale) for (q, loc, scale) in zip(qs, locs, scales)])
        refs = sc.norm.isf(qs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        # Degenerate scale = +inf pushes each tail to its infinite bound, while the
        # median short-circuit still returns loc (SciPy yields nan here)
        assert rl.norm.isf(0.3, 0.0, float('inf')) == float('inf')
        assert rl.norm.isf(0.7, 0.0, float('inf')) == float('-inf')
        assert rl.norm.isf(0.5, 4.0, float('inf')) == 4.0
 
    def test_04(self):
        for q in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.isf(q, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.isf(0.5, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.isf(0.5, 0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.MEDIAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormMedian:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(404)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.norm.median(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.median(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.median(0.0, float('inf')) == 0.0
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.median(loc, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.median(0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.MEAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormMean:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(505)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([1e10, -1e10,  0.0,   0.0, 1e-300, -1e-300])
        scales = np.array([ 1.0,   1.0, 1e-10, 1e10,    1.0,     1.0])
        outs = np.array([rl.norm.mean(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.mean(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.mean(0.0, float('inf')) == 0.0
 
    def test_04(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.mean(loc, 1.0)
 
    def test_05(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.mean(0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.VAR(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormVar:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.var(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(606)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.var(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([0.0,    0.0,   1e10, -1e10, float('nan'), float('inf')])
        scales = np.array([1e-150, 1e150,  1.0,   1.0,          1.0,          1.0])
        outs = np.array([rl.norm.var(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = np.array([scale ** 2 for scale in scales])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.var(0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.var(0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.STD(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormStd:
    def test_01(self):
        locs   = np.array([0.0, 1.0, 0.0, 5.0, -10.0, 1000.0, 0.0, 0.0, 3.7])
        scales = np.array([1.0, 1.0, 2.0, 0.5,   1.0,   10.0, 1e-6, 1e6, 2.1])
        outs = np.array([rl.norm.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.std(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        rng    = np.random.RandomState(707)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = sc.norm.std(locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        locs   = np.array([0.0,    0.0,   1e10, -1e10, float('nan'), float('inf')])
        scales = np.array([1e-300, 1e300,  1.0,   1.0,          1.0,          1.0])
        outs = np.array([rl.norm.std(loc, scale) for (loc, scale) in zip(locs, scales)])
        refs = scales
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.std(0.0, float('inf')) == float('inf')
 
    def test_04(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.std(0.0, scale)

#-----------------------------------------------------------------------------#
# ---- NORM.INTERVAL(confidence, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormInterval:
    def test_01(self):
        confs  = np.array([0.95, 0.90, 0.80, 0.99, 0.50, 0.95, 0.95, 0.80, 0.95, 0.95, 0.95, 0.95, 0.75, 0.99, 0.0])
        locs   = np.array([0.0,  0.0,  0.0,  0.0,  0.0,  5.0, -3.0, 100.0, 0.0,  0.0,  0.0, 10.0, -5.0, 50.0, 0.0])
        scales = np.array([1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,   1.0, 2.5,  0.1, 100.0, 3.0,  2.0, 10.0, 1.0])
        outs = np.array([rl.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.interval(1.0, 0.0, 1.0) == sc.norm.interval(1.0, 0.0, 1.0)
 
    def test_02(self):
        rng    = np.random.RandomState(808)
        confs  = rng.uniform(0.00001, 0.99999, 1000)
        locs   = rng.uniform(-1000.0, 1000.0, 1000)
        scales = rng.uniform(0.00001, 1000.0, 1000)
        outs = np.array([rl.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([sc.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        confs  = np.array([1e-10, 1 - 1e-10, 0.999999, 0.000001, 0.95,  0.95, 0.95])
        locs   = np.array([  0.0,        0.0,      0.0,      0.0,  1e6, -1e6,  0.0])
        scales = np.array([  1.0,        1.0,      1.0,      1.0, 1e-6,  1e6,  1e6])
        outs = np.array([rl.norm.interval(conf, loc, scale) for (conf, loc, scale) in zip(confs, locs, scales)])
        refs = np.array([(sc.norm.ppf((1 - conf) / 2, loc, scale),
                  sc.norm.isf((1 - conf) / 2, loc, scale))
                 for (conf, loc, scale) in zip(confs, locs, scales)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert rl.norm.interval(0.95, 0.0, float('inf')) == sc.norm.interval(0.95, 0.0, float('inf'))
 
    def test_04(self):
        for conf in [-0.1, -1.0, 1.1, 2.0, float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.interval(conf, 0.0, 1.0)
 
    def test_05(self):
        for loc in [float('inf'), float('-inf'), float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.interval(0.95, loc, 1.0)
 
    def test_06(self):
        for scale in [0.0, -1.0, -0.5, float('nan'), "abc"]:
            with pytest.raises(Exception):
                rl.norm.interval(0.95, 0.0, scale)
