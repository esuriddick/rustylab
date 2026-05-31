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
# ---- T.RVS(df, loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestTRVS:
    def test_01(self):
        out = rl.t.rvs(1, 0, 1, 10, 123)
        assert len(out) == 10

    def test_02(self):
        out1 = rl.t.rvs(2, 1, 5, 100, 999)
        out2 = rl.t.rvs(2, 1, 5, 100, 999)
        assert np.array_equal(out1, out2)

    def test_03(self):
        out = rl.t.rvs(20, 0, 0, 10, 123)
        assert np.array_equal(out, np.array([0] * 10))

    def test_04(self):
        out = rl.t.rvs(5, 10.0, 0, 10, 123)
        assert np.array_equal(out, np.array([10] * 10))

    def test_05(self):
        out = rl.t.rvs(2, 2.0, 0, 10, 123)
        assert np.array_equal(out, np.array([2] * 10))

    def test_06(self):
        df, loc, scale = 2, 5, 2
        samples = np.array(rl.t.rvs(df, loc, scale, 100000, 123))
        assert samples.mean() == pytest.approx(loc, abs = 1e-2, rel=1e-2)

    def test_07(self):
        df, loc, scale = 5, -2, 1
        samples = np.array(rl.t.rvs(df, loc, scale, 100000, 123))
        assert samples.mean() == pytest.approx(loc, abs = 1e-2, rel=1e-2)

    def test_08(self):
        df, loc, scale = 10, 5, 2
        samples = np.array(rl.t.rvs(df, loc, scale, 100000, 123))
        assert samples.var() == pytest.approx((scale ** 2) * df / (df - 2), abs = 1e-2, rel=1e-2)

    def test_09(self):
        df, loc, scale = 7.5, -3, 1
        samples = np.array(rl.t.rvs(df, loc, scale, 100000, 123))
        assert samples.var() == pytest.approx((scale ** 2) * df / (df - 2), abs = 1e-2, rel=1e-2)

    def test_10(self):
        out = rl.t.rvs(20, 3.0, 2.0, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_11(self):
        out = rl.t.rvs(1000, 1000, 10, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_13(self):
        with pytest.raises(Exception):
            rl.t.rvs(0, 2, 1, 5)

    def test_14(self):
        with pytest.raises(Exception):
            rl.t.rvs("abc", 2, 1, 5)

    def test_15(self):
        with pytest.raises(Exception):
            rl.t.rvs(float("inf"), 2, 1, 5)

    def test_16(self):
        with pytest.raises(Exception):
            rl.t.rvs(float("nan"), 2, 1, 5)

    def test_17(self):
        with pytest.raises(Exception):
            rl.t.rvs(5, "abc", 1, 5)

    def test_18(self):
        with pytest.raises(Exception):
            rl.t.rvs(5, float("inf"), 1, 5)

    def test_19(self):
        with pytest.raises(Exception):
            rl.t.rvs(5, float("nan"), 1, 5)

    def test_20(self):
        with pytest.raises(Exception):
            rl.t.rvs(5, 2, -1, 5)

    def test_21(self):
        with pytest.raises(Exception):
            rl.t.rvs(5, 2, float("inf"), 5)

    def test_22(self):
        with pytest.raises(Exception):
            rl.t.rvs(5, 2, float("nan"), 5)

#-----------------------------------------------------------------------------#
# ---- T.PDF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTPDF:
    def test_01(self):
        xs = np.array([0, 0.5, -1, 0.5, 3, 6, 5, 7, -3, 0, 0, 0, 0, 100, -100, 0.123, 0])
        dfs = np.array([2, 7, 20.3, 20, 2.5, 10, 1.5, 0.25, 100, 5, 5, 10.3, 85.7, 25, 25, 0.456, 2])
        locs = np.array([0, 5, -2.5, 0, 0, 0, 5, 5, -5, 0, 0, 0, 0, 0, 0, 0.789, 0])
        scales = np.array([1, 10, 7.5, 1, 1, 1, 1, 2, 2, 100, 0.01, 1e-6, 1e6, 1, 1, 1, float('inf')])
        outs = np.array([rl.t.pdf(x, df, loc, scale) for x, df, loc, scale in zip(xs, dfs, locs, scales)])
        refs = sc.t.pdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_01_special(self):
        xs = [-1.2345]
        dfs = [6789]
        locs = [0]
        scales = [1]
        outs = np.array([rl.t.pdf(x, df, loc, scale) for x, df, loc, scale in zip(xs, dfs, locs, scales)])
        wolfram_alpha_vals = [0.1861882172396764] # Values taken from Wolfram Alpha
        assert np.all(outs == pytest.approx(wolfram_alpha_vals, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(-1000, 1000, 1000)
        dfs = np.random.RandomState(101).uniform(0.001, 100, 1000)
        locs = np.random.RandomState(404).uniform(-100, 100, 1000)
        scales = np.random.RandomState(1337).uniform(0.001, 1000, 1000)
        outs = np.array([rl.t.pdf(q, df, loc, scale) for q, df, loc, scale in zip(xs, dfs, locs, scales)])
        refs = sc.t.pdf(xs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [-10000, -1000, -100, 100, 1000, 10000]
        dfs = np.linspace(0.01, 100, 1000)
        for df in dfs:
            for x in xs:
                assert rl.t.pdf(x, df, 0, 1) == pytest.approx(sc.t.pdf(x, df, 0, 1), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        with pytest.raises(Exception):
            for x in [float('inf'), float('nan')]:
                rl.t.pdf(x, 2, 0, 1)

    def test_05(self):
        with pytest.raises(Exception):
            for df in [0, -1, float('inf'), float('nan')]:
                rl.t.pdf(0, df, 0, 1)

    def test_06(self):
        with pytest.raises(Exception):
            for loc in [float('inf'), float('nan')]:
                rl.t.pdf(0, 2, loc, 1)

    def test_07(self):
        with pytest.raises(Exception):
            for scale in [0, -1, float('nan')]:
                rl.t.pdf(0, 2, 0, scale)

#-----------------------------------------------------------------------------#
# ---- T.CDF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTCDF:
    def test_01(self):
        assert rl.t.cdf(0.0, 2.0) == sc.t.cdf(0.0, 2.0)

    def test_02(self):
        assert rl.t.cdf(0.5, 7.0, 5.0, 10.0) == pytest.approx(sc.t.cdf(0.5, 7.0, 5.0, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.t.cdf(-1.0, 20.3, -2.5, 7.5) == pytest.approx(sc.t.cdf(-1.0, 20.3, -2.5, 7.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.t.cdf(-1.2345, 6789) == pytest.approx((1.0 - rl.t.cdf(1.2345, 6789)), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.t.cdf(0.5, 20) == pytest.approx(sc.t.cdf(0.5, 20), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.t.cdf(3.0, 2.5, 0.0, 1.0) == sc.t.cdf(3.0, 2.5, 0.0, 1.0)

    def test_07(self):
        assert rl.t.cdf(6.0, 10.0, 0.0, 1.0) == sc.t.cdf(6.0, 10.0, 0.0, 1.0)

    def test_08(self):
        assert rl.t.cdf(5.0, 1.5, 5.0, 1.0) == sc.t.cdf(5.0, 1.5, 5.0, 1.0)

    def test_09(self):
        assert rl.t.cdf(7.0, 0.25, 5.0, 2.0) == sc.t.cdf(7.0, 0.25, 5.0, 2.0)

    def test_10(self):
        assert rl.t.cdf(-3.0, 100, -5.0, 2.0) == sc.t.cdf(-3.0, 100, -5.0, 2.0)

    def test_11(self):
        assert rl.t.cdf(0.0, 5.0, 0.0, 100.0) == sc.t.cdf(0.0, 5.0, 0.0, 100.0)

    def test_12(self):
        assert rl.t.cdf(0.0, 5.0, 0.0, 0.01) == sc.t.cdf(0.0, 5.0, 0.0, 0.01)

    def test_13(self):
        assert rl.t.cdf(0.0, 10.3, 0.0, 1e-6) == sc.t.cdf(0.0, 10.3, 0.0, 1e-6)

    def test_14(self):
        assert rl.t.cdf(0.0, 85.7, 0.0, 1e6) == sc.t.cdf(0.0, 85.7, 0.0, 1e6)

    def test_15(self):
        assert rl.t.cdf(100.0, 25.0, 0.0, 1.0) == sc.t.cdf(100.0, 25.0, 0.0, 1.0)

    def test_16(self):
        assert rl.t.cdf(-100.0, 25.0, 0.0, 1.0) == pytest.approx(sc.t.cdf(-100.0, 25.0, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        loc = 3.7
        delta = 2.5
        df = 8.4
        assert rl.t.cdf(loc + delta, df, loc, 1.0) == 1.0 - rl.t.cdf(loc - delta, df, loc, 1.0)

    def test_18(self):
        assert rl.t.cdf(1e4, 1e4, 1e4, 1e3) == sc.t.cdf(1e4, 1e4, 1e4, 1e3)

    def test_19(self):
        assert rl.t.cdf(0.123, 0.456, 0.789) == sc.t.cdf(0.123, 0.456, 0.789)

    def test_20(self):
        df, loc, scale = 5.0, 2.0, 3.0
        xs = np.random.RandomState(42).uniform(-10, 10, 200)
        outs = np.array([rl.t.cdf(x, df, loc, scale) for x in xs])
        refs = sc.t.cdf(xs, df, loc, scale)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_21(self):
        with pytest.raises(Exception):
            rl.t.cdf(0.0, 1.0, 0.0, 0.0)

    def test_22(self):
        with pytest.raises(Exception):
            rl.t.cdf(0.0, 1.0, 0.0, -1.0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.t.cdf(float("inf"), 1.0, 0.0, 1.0)

    def test_24(self):
        with pytest.raises(Exception):
            rl.t.cdf(float("nan"), 1.0, 0.0, 1.0)

    def test_25(self):
        with pytest.raises(Exception):
            rl.t.cdf(0.0, float("inf"), 0.0, 1.0)

    def test_26(self):
        with pytest.raises(Exception):
            rl.t.cdf(0.0, float("nan"), 0.0, 1.0)

    def test_27(self):
        with pytest.raises(Exception):
            rl.t.cdf(0.0, 1.0, float("inf"), 1.0)

    def test_28(self):
        with pytest.raises(Exception):
            rl.t.cdf(0.0, 1.0, float("nan"), 1.0)

    def test_29(self):
        assert rl.t.cdf(0.0, 1.0, 0.0, float("inf")) == 0

    def test_30(self):
        with pytest.raises(Exception):
            rl.t.cdf(0.0, 1.0, 0.0, float("nan"))

#-----------------------------------------------------------------------------#
# ---- T.SF(x, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTSF:
    def test_01(self):
        assert rl.t.sf(0.0, 2.0) == sc.t.sf(0.0, 2.0)

    def test_02(self):
        assert rl.t.sf(0.5, 7.0, 5.0, 10.0) == pytest.approx(sc.t.sf(0.5, 7.0, 5.0, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.t.sf(-1.0, 20.3, -2.5, 7.5) == pytest.approx(sc.t.sf(-1.0, 20.3, -2.5, 7.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.t.sf(-1.2345, 6789) == (1.0 - rl.t.sf(1.2345, 6789))

    def test_05(self):
        assert rl.t.sf(0.5, 20) == pytest.approx(sc.t.sf(0.5, 20), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.t.sf(3.0, 2.5, 0.0, 1.0) == sc.t.sf(3.0, 2.5, 0.0, 1.0)

    def test_07(self):
        assert rl.t.sf(6.0, 10.0, 0.0, 1.0) == sc.t.sf(6.0, 10.0, 0.0, 1.0)

    def test_08(self):
        assert rl.t.sf(5.0, 1.5, 5.0, 1.0) == sc.t.sf(5.0, 1.5, 5.0, 1.0)

    def test_09(self):
        assert rl.t.sf(7.0, 0.25, 5.0, 2.0) == pytest.approx(sc.t.sf(7.0, 0.25, 5.0, 2.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        assert rl.t.sf(-3.0, 100, -5.0, 2.0) == pytest.approx(sc.t.sf(-3.0, 100, -5.0, 2.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        assert rl.t.sf(0.0, 5.0, 0.0, 100.0) == sc.t.sf(0.0, 5.0, 0.0, 100.0)

    def test_12(self):
        assert rl.t.sf(0.0, 5.0, 0.0, 0.01) == sc.t.sf(0.0, 5.0, 0.0, 0.01)

    def test_13(self):
        assert rl.t.sf(0.0, 10.3, 0.0, 1e-6) == sc.t.sf(0.0, 10.3, 0.0, 1e-6)

    def test_14(self):
        assert rl.t.sf(0.0, 85.7, 0.0, 1e6) == sc.t.sf(0.0, 85.7, 0.0, 1e6)

    def test_15(self):
        assert rl.t.sf(100.0, 25.0, 0.0, 1.0) == pytest.approx(sc.t.sf(100.0, 25.0, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        assert rl.t.sf(-100.0, 25.0, 0.0, 1.0) == sc.t.sf(-100.0, 25.0, 0.0, 1.0)

    def test_17(self):
        loc = 3.7
        delta = 2.5
        df = 8.4
        assert rl.t.sf(loc + delta, df, loc, 1.0) == pytest.approx(1.0 - rl.t.sf(loc - delta, df, loc, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        assert rl.t.sf(1e4, 1e4, 1e4, 1e3) == sc.t.sf(1e4, 1e4, 1e4, 1e3)

    def test_19(self):
        assert rl.t.sf(0.123, 0.456, 0.789) == sc.t.sf(0.123, 0.456, 0.789)

    def test_20(self):
        df, loc, scale = 5.0, 2.0, 3.0
        xs = np.random.RandomState(42).uniform(-10, 10, 200)
        outs = np.array([rl.t.sf(x, df, loc, scale) for x in xs])
        refs = sc.t.sf(xs, df, loc, scale)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_21(self):
        with pytest.raises(Exception):
            rl.t.sf(0.0, 1.0, 0.0, 0.0)

    def test_22(self):
        with pytest.raises(Exception):
            rl.t.sf(0.0, 1.0, 0.0, -1.0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.t.sf(float("inf"), 1.0, 0.0, 1.0)

    def test_24(self):
        with pytest.raises(Exception):
            rl.t.sf(float("nan"), 1.0, 0.0, 1.0)

    def test_25(self):
        with pytest.raises(Exception):
            rl.t.sf(0.0, float("inf"), 0.0, 1.0)

    def test_26(self):
        with pytest.raises(Exception):
            rl.t.sf(0.0, float("nan"), 0.0, 1.0)

    def test_27(self):
        with pytest.raises(Exception):
            rl.t.sf(0.0, 1.0, float("inf"), 1.0)

    def test_28(self):
        with pytest.raises(Exception):
            rl.t.sf(0.0, 1.0, float("nan"), 1.0)

    def test_29(self):
        assert rl.t.sf(0.0, 1.0, 0.0, float("inf")) == 0

    def test_30(self):
        with pytest.raises(Exception):
            rl.t.sf(0.0, 1.0, 0.0, float("nan"))

#-----------------------------------------------------------------------------#
# ---- T.PPF(q, df, loc, scale)
#-----------------------------------------------------------------------------#
class TestTPPF:
    def test_01(self):
        qs = np.array([0.5, 0.8413447460685429, 0.15865525393145707, 0.5, 0.8413447460685429, 0.9772498680518208, 0.5, 0.5, 0.8413447460685429, 0.15865525393145707, 0.5, 0.5, 0.5, 0.5, 0.5, 0.15865525393145707, 0.5, 0.15865525393145707])
        dfs = np.array([2, 5, 4.5, 10, 3.5, 5, 20, 25, 15, 15, 100, 0.05, 0.05, 0.01, 0.01, 5.15, 30, 5.15])
        locs = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 100, 0, 0, 1000, -1000, 10, -10, -10])
        scales = np.array([1, 1, 1, 1, 1, 1, 2, 0.5, 2, 2, 10, 1e-6, 1e6, 100, 100, 2, 1, 2])
        outs = np.array([rl.t.ppf(q, df, loc, scale) for q, df, loc, scale in zip(qs, dfs, locs, scales)])
        refs = sc.t.ppf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        qs = np.random.RandomState(42).uniform(0.001, 0.999, 1000)
        dfs = np.random.RandomState(101).uniform(0.001, 100, 1000)
        locs = np.random.RandomState(404).uniform(-100, 100, 1000)
        scales = np.random.RandomState(1337).uniform(0.001, 1000, 1000)
        outs = np.array([rl.t.ppf(q, df, loc, scale) for q, df, loc, scale in zip(qs, dfs, locs, scales)])
        refs = sc.t.ppf(qs, dfs, locs, scales)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        qs = [0.001, 0.0001, 0.00001, 0.000001, 0.999, 0.9999, 0.99999, 0.999999]
        dfs = np.linspace(0.01, 100, 1000)
        for df in dfs:
            for q in qs:
                assert rl.t.ppf(q, df, 0, 1) == pytest.approx(sc.t.ppf(q, df, 0, 1), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        qs = np.linspace(0.001, 0.999, 1000)
        dfs = np.linspace(0.5, 100, 1000)
        for df in dfs:
            vals = np.array([rl.t.ppf(q, df, 0, 1) for q in qs])
            assert np.all(np.diff(vals) > 0)

    def test_05(self):
        with pytest.raises(Exception):
            for q in [-0.5, 1.5, float('inf'), float('nan')]:
                rl.t.ppf(q, 2, 0, 1)

    def test_06(self):
        with pytest.raises(Exception):
            for df in [-0.5, float('inf'), float('nan')]:
                rl.t.ppf(0.5, df, 0, 1)

    def test_07(self):
        with pytest.raises(Exception):
            for loc in [-0.5, float('inf'), float('nan')]:
                rl.t.ppf(0.5, 2, loc, 1)

    def test_08(self):
        with pytest.raises(Exception):
            for scale in [-0.5, float('nan')]:
                rl.t.ppf(0.5, 2, 0, scale)