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
# ---- NORM.RVS(loc, scale, size, random_state)
#-----------------------------------------------------------------------------#
class TestNormRVS:
    def test_01(self):
        out = rl.norm.rvs(0, 1, 3, 123)
        assert len(out) == 3

    def test_02(self):
        out1 = rl.norm.rvs(0, 1, 5, 999)
        out2 = rl.norm.rvs(0, 1, 5, 999)
        assert out1 == out2

    def test_03(self):
        out = rl.norm.rvs(5, 2, 100, 42)
        assert all(x >= -3 and x <= 13  for x in out)

    def test_04(self):
        out = rl.norm.rvs(0, 0, 10, 123)
        assert out == [0.0] * 10

    def test_05(self):
        out = rl.norm.rvs(10.0, 0, 10, 123)
        assert out == [10.0] * 10

    def test_06(self):
        out = rl.norm.rvs(0.0, 0, 10, 123)
        assert out == [0.0] * 10

    def test_07(self):
        loc, scale = 5, 2
        samples = np.array(rl.norm.rvs(loc, scale, 20000, 123))
        assert samples.mean() == pytest.approx(loc, abs = 1e-2, rel=1e-2)

    def test_08(self):
        loc, scale = 0, 1
        samples = np.array(rl.norm.rvs(loc, scale, 20000, 123))
        assert samples.mean() == pytest.approx(loc, abs = 1e-2, rel=1e-2)

    def test_09(self):
        loc, scale = 5, 2
        samples = np.array(rl.norm.rvs(loc, scale, 20000, 123))
        assert samples.var() == pytest.approx(scale ** 2, abs = 1e-2, rel=1e-2)

    def test_10(self):
        loc, scale = 0, 1
        samples = np.array(rl.norm.rvs(loc, scale, 20000, 123))
        assert samples.var() == pytest.approx(scale ** 2, abs = 1e-2, rel=1e-2)

    def test_11(self):
        out = rl.norm.rvs(3.0, 2.0, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_12(self):
        out = rl.norm.rvs(1000, 10, 5000, 123)
        assert all(isinstance(x, float) for x in out)

    def test_13(self):
        loc, scale = 20, 5
        out = rl.norm.rvs(loc, scale, 2000, 123)
        assert all(x >= 0 and x <= 40 for x in out)

    def test_14(self):
        with pytest.raises(Exception):
            rl.norm.rvs(float('inf'), 1, 5)

    def test_15(self):
        with pytest.raises(Exception):
            rl.norm.rvs("abc", 1, 5)

    def test_16(self):
        with pytest.raises(Exception):
            rl.norm.rvs(0, -1, 5)

    def test_17(self):
        with pytest.raises(Exception):
            rl.norm.rvs(0, float('inf'), 5)

    def test_18(self):
        with pytest.raises(Exception):
            rl.norm.rvs(0, 1, -5)

    def test_19(self):
        with pytest.raises(Exception):
            rl.norm.rvs(0, 1, 5, "abc")

#-----------------------------------------------------------------------------#
# ---- NORM.PDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormPDF:
    def test_01(self):
        assert rl.norm.pdf(0.0, 0.0, 1.0) == sc.norm.pdf(0.0, 0.0, 1.0)

    def test_02(self):
        assert rl.norm.pdf(1.0, 0.0, 1.0) == sc.norm.pdf(1.0, 0.0, 1.0)

    def test_03(self):
        assert rl.norm.pdf(-1.0, 0.0, 1.0) == sc.norm.pdf(-1.0, 0.0, 1.0)

    def test_04(self):
        assert rl.norm.pdf(-1.0, 0.0, 1.0) == rl.norm.pdf(1.0, 0.0, 1.0)

    def test_05(self):
        assert rl.norm.pdf(2.0, 0.0, 1.0) == sc.norm.pdf(2.0, 0.0, 1.0)

    def test_06(self):
        assert rl.norm.pdf(3.0, 0.0, 1.0) == sc.norm.pdf(3.0, 0.0, 1.0)

    def test_07(self):
        assert rl.norm.pdf(6.0, 0.0, 1.0) == sc.norm.pdf(6.0, 0.0, 1.0)

    def test_08(self):
        assert rl.norm.pdf(5.0, 5.0, 1.0) == sc.norm.pdf(5.0, 5.0, 1.0)

    def test_09(self):
        assert rl.norm.pdf(7.0, 5.0, 2.0) == sc.norm.pdf(7.0, 5.0, 2.0)

    def test_10(self):
        assert rl.norm.pdf(-3.0, -5.0, 2.0) == sc.norm.pdf(-3.0, -5.0, 2.0)

    def test_11(self):
        assert rl.norm.pdf(0.0, 0.0, 100.0) == sc.norm.pdf(0.0, 0.0, 100.0)

    def test_12(self):
        assert rl.norm.pdf(0.0, 0.0, 0.01) == sc.norm.pdf(0.0, 0.0, 0.01)

    def test_13(self):
        assert rl.norm.pdf(0.0, 0.0, 1e-6) == sc.norm.pdf(0.0, 0.0, 1e-6)

    def test_14(self):
        assert rl.norm.pdf(0.0, 0.0, 1e6) == sc.norm.pdf(0.0, 0.0, 1e6)

    def test_15(self):
        assert rl.norm.pdf(100.0, 0.0, 1.0) == sc.norm.pdf(100.0, 0.0, 1.0)

    def test_16(self):
        assert rl.norm.pdf(-100.0, 0.0, 1.0) == sc.norm.pdf(-100.0, 0.0, 1.0)

    def test_17(self):
        loc = 3.7
        delta = 2.5
        assert rl.norm.pdf(loc + delta, loc, 1.0) == rl.norm.pdf(loc - delta, loc, 1.0)

    def test_18(self):
        assert rl.norm.pdf(1e4, 1e4, 1e3) == sc.norm.pdf(1e4, 1e4, 1e3)

    def test_19(self):
        assert rl.norm.pdf(0.123, 0.456, 0.789) == pytest.approx(sc.norm.pdf(0.123, 0.456, 0.789), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        loc, scale = 2.0, 3.0
        xs = np.random.RandomState(42).uniform(-10, 10, 200)
        outs = np.array([rl.norm.pdf(x, loc, scale) for x in xs])
        refs = sc.norm.pdf(xs, loc, scale)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_21(self):
        with pytest.raises(Exception):
            rl.norm.pdf(0.0, 0.0, 0.0)

    def test_22(self):
        with pytest.raises(Exception):
            rl.norm.pdf(0.0, 0.0, -1.0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.norm.pdf(float("inf"), 0.0, 1.0)

    def test_24(self):
        with pytest.raises(Exception):
            rl.norm.pdf(float("nan"), 0.0, 1.0)

    def test_25(self):
        with pytest.raises(Exception):
            rl.norm.pdf(0.0, float("inf"), 1.0)

    def test_26(self):
        with pytest.raises(Exception):
            rl.norm.pdf(0.0, float("nan"), 1.0)

    def test_27(self):
        assert rl.norm.pdf(0.0, 0.0, float("inf")) == 0

    def test_28(self):
        with pytest.raises(Exception):
            rl.norm.pdf(0.0, 0.0, float("nan"))

#-----------------------------------------------------------------------------#
# ---- NORM.CDF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormCDF:
    def test_01(self):
        assert rl.norm.cdf(0, 0, 1) == sc.norm.cdf(0, 0, 1)

    def test_02(self):
        assert rl.norm.cdf(1, 0, 1) == sc.norm.cdf(1, 0, 1)

    def test_03(self):
        assert rl.norm.cdf(-1, 0, 1) == pytest.approx(sc.norm.cdf(-1, 0, 1), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.norm.cdf(0, 1, 1) == pytest.approx(sc.norm.cdf(0, 1, 1), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.norm.cdf(1, 1, 1) == sc.norm.cdf(1, 1, 1)

    def test_06(self):
        assert rl.norm.cdf(2, 0, 1) == sc.norm.cdf(2, 0, 1)

    def test_07(self):
        assert rl.norm.cdf(0, 0, 2) == sc.norm.cdf(0, 0, 2)

    def test_08(self):
        assert rl.norm.cdf(0, 0, 0.5) == sc.norm.cdf(0, 0, 0.5)

    def test_09(self):
        assert rl.norm.cdf(1, 0, 2) == sc.norm.cdf(1, 0, 2)

    def test_10(self):
        assert rl.norm.cdf(-1, 0, 2) == sc.norm.cdf(-1, 0, 2)

    def test_11(self):
        assert rl.norm.cdf(10, 0, 1) == sc.norm.cdf(10, 0, 1)

    def test_12(self):
        assert rl.norm.cdf(-10, 0, 1) == pytest.approx(sc.norm.cdf(-10, 0, 1), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        assert rl.norm.cdf(100, 100, 10) == sc.norm.cdf(100, 100, 10)

    def test_14(self):
        assert rl.norm.cdf(1, 0, 1e-6) == sc.norm.cdf(1, 0, 1e-6)

    def test_15(self):
        assert rl.norm.cdf(1, 0, 1e6) == pytest.approx(sc.norm.cdf(1, 0, 1e6), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        assert rl.norm.cdf(1000, 1000, 100) == sc.norm.cdf(1000, 1000, 100)

    def test_17(self):
        assert rl.norm.cdf(-1000, -1000, 100) == sc.norm.cdf(-1000, -1000, 100)

    def test_18(self):
        assert rl.norm.cdf(5, 10, 2) == pytest.approx(sc.norm.cdf(5, 10, 2), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        assert rl.norm.cdf(0, -10, 1) == sc.norm.cdf(0, -10, 1)

    def test_20(self):
        assert rl.norm.cdf(-5, -10, 2) == sc.norm.cdf(-5, -10, 2)

    def test_21(self):
        loc = 100.0
        scale = 10.0
        xs = np.random.RandomState(101).normal(loc, scale, 200)
        outs = np.array([rl.norm.cdf(x, loc, scale) for x in xs])
        refs = sc.norm.cdf(xs, loc, scale)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.norm.cdf(5, 0, 0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.norm.cdf(5, 0, -1)

    def test_24(self):
        with pytest.raises(Exception):
            rl.norm.cdf(float('nan'), 0, 1)

    def test_25(self):
        with pytest.raises(Exception):
            rl.norm.cdf(0, float('nan'), 1)

    def test_26(self):
        with pytest.raises(Exception):
            rl.norm.cdf(0, 0, float('nan'))

    def test_27(self):
        with pytest.raises(Exception):
            rl.norm.cdf(float('inf'), 0, 1)

    def test_28(self):
        with pytest.raises(Exception):
            rl.norm.cdf(0, float('inf'), 1)

    def test_29(self):
        assert rl.norm.cdf(0, 0, float('inf')) == 0.5

    def test_30(self):
        loc, scale = 3.7, 2.1
        for d in [0.1, 1.0, 3.0, 10.0]:
            upper = rl.norm.cdf(loc + d, loc, scale)
            lower = rl.norm.cdf(loc - d, loc, scale)
            assert upper + lower == 1.0

    def test_31(self):
        assert rl.norm.cdf(38, 0, 1) == sc.norm.cdf(38, 0, 1)

    def test_32(self):
        assert rl.norm.cdf(-38, 0, 1) == pytest.approx(sc.norm.cdf(-38, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_33(self):
        for loc, scale in [(0.0, 1.0), (5.0, 2.0), (-3.0, 0.5)]:
            assert rl.norm.cdf(loc, loc, scale) == 0.5

    def test_34(self):
        xs = np.linspace(-5, 5, 50)
        vals = np.array([rl.norm.cdf(x, 0, 1) for x in xs])
        assert np.all(np.diff(vals) > 0)

#-----------------------------------------------------------------------------#
# ---- NORM.SF(x, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormSF:
    def test_01(self):
        assert rl.norm.sf(0, 0, 1) == sc.norm.sf(0, 0, 1)

    def test_02(self):
        assert rl.norm.sf(1, 0, 1) == pytest.approx(sc.norm.sf(1, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_03(self):
        assert rl.norm.sf(-1, 0, 1) == sc.norm.sf(-1, 0, 1)

    def test_04(self):
        assert rl.norm.sf(0, 1, 1) == sc.norm.sf(0, 1, 1)

    def test_05(self):
        assert rl.norm.sf(1, 1, 1) == sc.norm.sf(1, 1, 1)

    def test_06(self):
        assert rl.norm.sf(2, 0, 1) == sc.norm.sf(2, 0, 1)

    def test_07(self):
        assert rl.norm.sf(0, 0, 2) == sc.norm.sf(0, 0, 2)

    def test_08(self):
        assert rl.norm.sf(0, 0, 0.5) == sc.norm.sf(0, 0, 0.5)

    def test_09(self):
        assert rl.norm.sf(1, 0, 2) == sc.norm.sf(1, 0, 2)

    def test_10(self):
        assert rl.norm.sf(-1, 0, 2) == sc.norm.sf(-1, 0, 2)

    def test_11(self):
        assert rl.norm.sf(10, 0, 1) == pytest.approx(sc.norm.sf(10, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_12(self):
        assert rl.norm.sf(-10, 0, 1) == sc.norm.sf(-10, 0, 1)

    def test_13(self):
        assert rl.norm.sf(100, 100, 10) == sc.norm.sf(100, 100, 10)

    def test_14(self):
        assert rl.norm.sf(1, 0, 1e-6) == sc.norm.sf(1, 0, 1e-6)

    def test_15(self):
        assert rl.norm.sf(1, 0, 1e6) == sc.norm.sf(1, 0, 1e6)

    def test_16(self):
        assert rl.norm.sf(1000, 1000, 100) == sc.norm.sf(1000, 1000, 100)

    def test_17(self):
        assert rl.norm.sf(-1000, -1000, 100) == sc.norm.sf(-1000, -1000, 100)

    def test_18(self):
        assert rl.norm.sf(5, 10, 2) == sc.norm.sf(5, 10, 2)

    def test_19(self):
        assert rl.norm.sf(0, -10, 1) == pytest.approx(sc.norm.sf(0, -10, 1), rel=rel_thresh, abs=abs_thresh)

    def test_20(self):
        assert rl.norm.sf(-5, -10, 2) == pytest.approx(sc.norm.sf(-5, -10, 2), rel=rel_thresh, abs=abs_thresh)

    def test_21(self):
        loc = 100.0
        scale = 10.0
        xs = np.random.RandomState(101).normal(loc, scale, 200)
        outs = np.array([rl.norm.sf(x, loc, scale) for x in xs])
        refs = sc.norm.sf(xs, loc, scale)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.norm.sf(5, 0, 0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.norm.sf(5, 0, -1)

    def test_24(self):
        with pytest.raises(Exception):
            rl.norm.sf(float('nan'), 0, 1)

    def test_25(self):
        with pytest.raises(Exception):
            rl.norm.sf(0, float('nan'), 1)

    def test_26(self):
        with pytest.raises(Exception):
            rl.norm.sf(0, 0, float('nan'))

    def test_27(self):
        with pytest.raises(Exception):
            rl.norm.sf(float('inf'), 0, 1)

    def test_28(self):
        with pytest.raises(Exception):
            rl.norm.sf(0, float('inf'), 1)

    def test_29(self):
        assert rl.norm.sf(0, 0, float('inf')) == sc.norm.sf(0, 0, float('inf'))

    def test_30(self):
        loc, scale = 3.7, 2.1
        for d in [0.1, 1.0, 3.0, 10.0]:
            upper = rl.norm.sf(loc + d, loc, scale)
            lower = rl.norm.sf(loc - d, loc, scale)
            assert upper + lower == 1.0

    def test_31(self):
        assert rl.norm.sf(38, 0, 1) == pytest.approx(sc.norm.sf(38, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_32(self):
        assert rl.norm.sf(-38, 0, 1) == sc.norm.sf(-38, 0, 1)

    def test_33(self):
        for loc, scale in [(0.0, 1.0), (5.0, 2.0), (-3.0, 0.5)]:
            assert rl.norm.sf(loc, loc, scale) == 0.5

    def test_34(self):
        xs = np.linspace(-5, 5, 50)
        vals = np.array([rl.norm.sf(x, 0, 1) for x in xs])
        assert np.all(np.diff(vals) < 0)

#-----------------------------------------------------------------------------#
# ---- NORM.PPF(q, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormPPF:
    def test_01(self):
        assert rl.norm.ppf(0.5, 0, 1) == sc.norm.ppf(0.5, 0, 1)

    def test_02(self):
        assert rl.norm.ppf(0.8413447460685429, 0, 1) == sc.norm.ppf(0.8413447460685429, 0, 1)

    def test_03(self):
        assert rl.norm.ppf(0.15865525393145707, 0, 1) == sc.norm.ppf(0.15865525393145707, 0, 1)

    def test_04(self):
        assert rl.norm.ppf(0.5, 1, 1) == sc.norm.ppf(0.5, 1, 1)

    def test_05(self):
        assert rl.norm.ppf(0.8413447460685429, 1, 1) == sc.norm.ppf(0.8413447460685429, 1, 1)

    def test_06(self):
        assert rl.norm.ppf(0.9772498680518208, 0, 1) == pytest.approx(sc.norm.ppf(0.9772498680518208, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_07(self):
        assert rl.norm.ppf(0.5, 0, 2) == sc.norm.ppf(0.5, 0, 2)

    def test_08(self):
        assert rl.norm.ppf(0.5, 0, 0.5) == sc.norm.ppf(0.5, 0, 0.5)

    def test_09(self):
        assert rl.norm.ppf(0.8413447460685429, 0, 2) == sc.norm.ppf(0.8413447460685429, 0, 2)

    def test_10(self):
        assert rl.norm.ppf(0.15865525393145707, 0, 2) == sc.norm.ppf(0.15865525393145707, 0, 2)

    def test_11(self):
        assert rl.norm.ppf(0.9999999999999999, 0, 1) == pytest.approx(sc.norm.ppf(0.9999999999999999, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_12(self):
        assert rl.norm.ppf(0.0000000000000001, 0, 1) == pytest.approx(sc.norm.ppf(0.0000000000000001, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_13(self):
        assert rl.norm.ppf(0.5, 100, 10) == sc.norm.ppf(0.5, 100, 10)

    def test_14(self):
        assert rl.norm.ppf(0.5, 0, 1e-6) == sc.norm.ppf(0.5, 0, 1e-6)

    def test_15(self):
        assert rl.norm.ppf(0.5, 0, 1e6) == sc.norm.ppf(0.5, 0, 1e6)

    def test_16(self):
        assert rl.norm.ppf(0.5, 1000, 100) == sc.norm.ppf(0.5, 1000, 100)

    def test_17(self):
        assert rl.norm.ppf(0.5, -1000, 100) == sc.norm.ppf(0.5, -1000, 100)

    def test_18(self):
        assert rl.norm.ppf(0.15865525393145707, 10, 2) == sc.norm.ppf(0.15865525393145707, 10, 2)

    def test_19(self):
        assert rl.norm.ppf(0.5, -10, 1) == sc.norm.ppf(0.5, -10, 1)

    def test_20(self):
        assert rl.norm.ppf(0.15865525393145707, -10, 2) == sc.norm.ppf(0.15865525393145707, -10, 2)

    def test_21(self):
        loc = 100.0
        scale = 10.0
        qs = np.random.RandomState(101).uniform(0.001, 0.999, 200)
        outs = np.array([rl.norm.ppf(q, loc, scale) for q in qs])
        refs = sc.norm.ppf(qs, loc, scale)
        assert np.all(outs == pytest.approx(refs, rel=rel_thresh, abs=abs_thresh))

    def test_22(self):
        with pytest.raises(Exception):
            rl.norm.ppf(0.5, 0, 0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.norm.ppf(0.5, 0, -1)

    def test_24(self):
        with pytest.raises(Exception):
            rl.norm.ppf(float('nan'), 0, 1)

    def test_25(self):
        with pytest.raises(Exception):
            rl.norm.ppf(0.5, float('nan'), 1)

    def test_26(self):
        with pytest.raises(Exception):
            rl.norm.ppf(0.5, 0, float('nan'))

    def test_27(self):
        with pytest.raises(Exception):
            rl.norm.ppf(-0.1, 0, 1)

    def test_28(self):
        with pytest.raises(Exception):
            rl.norm.ppf(1.1, 0, 1)

    def test_29(self):
        with pytest.raises(Exception):
            rl.norm.ppf(float('inf'), 0, 1)

    def test_30(self):
        loc, scale = 3.7, 2.1
        for q in [0.1, 0.5, 0.9]:
            x = rl.norm.ppf(q, loc, scale)
            assert sc.norm.cdf(x, loc, scale) == pytest.approx(q, rel=rel_thresh, abs=abs_thresh)

    def test_31(self):
        assert rl.norm.ppf(0.9999999999999999, 0, 1) == pytest.approx(sc.norm.ppf(0.9999999999999999, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_32(self):
        assert rl.norm.ppf(0.0000000000000001, 0, 1) == pytest.approx(sc.norm.ppf(0.0000000000000001, 0, 1), rel=rel_thresh, abs=abs_thresh)

    def test_33(self):
        for loc, scale in [(0.0, 1.0), (5.0, 2.0), (-3.0, 0.5)]:
            assert rl.norm.ppf(0.5, loc, scale) == loc

    def test_34(self):
        qs = np.linspace(0.001, 0.999, 50)
        vals = np.array([rl.norm.ppf(q, 0, 1) for q in qs])
        assert np.all(np.diff(vals) > 0)

#-----------------------------------------------------------------------------#
# ---- NORM.MEDIAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormMedian:
    def test_01(self):
        assert rl.norm.median(0.0, 1.0) == sc.norm.median(0.0, 1.0)

    def test_02(self):
        assert rl.norm.median(1.0, 1.0) == sc.norm.median(1.0, 1.0)

    def test_03(self):
        assert rl.norm.median(0.0, 2.0) == sc.norm.median(0.0, 2.0)

    def test_04(self):
        assert rl.norm.median(5.0, 0.5) == sc.norm.median(5.0, 0.5)

    def test_05(self):
        assert rl.norm.median(-10.0, 1.0) == sc.norm.median(-10.0, 1.0)

    def test_06(self):
        assert rl.norm.median(1000.0, 10.0) == sc.norm.median(1000.0, 10.0)

    def test_07(self):
        assert rl.norm.median(0.0, 1e-6) == sc.norm.median(0.0, 1e-6)

    def test_08(self):
        assert rl.norm.median(0.0, 1e6) == sc.norm.median(0.0, 1e6)

    def test_09(self):
        assert rl.norm.median(3.7, 2.1) == sc.norm.median(3.7, 2.1)

    def test_10(self):
        for loc, scale in [(0.0, 1.0), (5.0, 2.0), (-3.0, 0.5)]:
            assert rl.norm.median(loc, scale) == loc

    def test_11(self):
        with pytest.raises(Exception):
            rl.norm.median(0.0, 0.0)

    def test_12(self):
        with pytest.raises(Exception):
            rl.norm.median(0.0, -1.0)

    def test_13(self):
        with pytest.raises(Exception):
            rl.norm.median(float('nan'), 1.0)

    def test_14(self):
        with pytest.raises(Exception):
            rl.norm.median(0.0, float('nan'))

    def test_15(self):
        with pytest.raises(Exception):
            rl.norm.median(float('inf'), 1.0)

    def test_16(self):
        assert rl.norm.median(0.0, float('inf')) == 0.0

#-----------------------------------------------------------------------------#
# ---- NORM.MEAN(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormMean:
    def test_01(self):
        assert rl.norm.mean(0.0, 1.0) == sc.norm.mean(0.0, 1.0)

    def test_02(self):
        assert rl.norm.mean(1.0, 1.0) == sc.norm.mean(1.0, 1.0)

    def test_03(self):
        assert rl.norm.mean(0.0, 2.0) == sc.norm.mean(0.0, 2.0)

    def test_04(self):
        assert rl.norm.mean(5.0, 0.5) == sc.norm.mean(5.0, 0.5)

    def test_05(self):
        assert rl.norm.mean(-10.0, 1.0) == sc.norm.mean(-10.0, 1.0)

    def test_06(self):
        assert rl.norm.mean(1000.0, 10.0) == sc.norm.mean(1000.0, 10.0)

    def test_07(self):
        assert rl.norm.mean(0.0, 1e-6) == sc.norm.mean(0.0, 1e-6)

    def test_08(self):
        assert rl.norm.mean(0.0, 1e6) == sc.norm.mean(0.0, 1e6)

    def test_09(self):
        assert rl.norm.mean(3.7, 2.1) == sc.norm.mean(3.7, 2.1)

    def test_10(self):
        for loc, scale in [(0.0, 1.0), (5.0, 2.0), (-3.0, 0.5)]:
            assert rl.norm.mean(loc, scale) == loc

    def test_11(self):
        with pytest.raises(Exception):
            rl.norm.mean(0.0, 0.0)

    def test_12(self):
        with pytest.raises(Exception):
            rl.norm.mean(0.0, -1.0)

    def test_13(self):
        with pytest.raises(Exception):
            rl.norm.mean(float('nan'), 1.0)

    def test_14(self):
        with pytest.raises(Exception):
            rl.norm.mean(0.0, float('nan'))

    def test_15(self):
        with pytest.raises(Exception):
            rl.norm.mean(float('inf'), 1.0)

    def test_16(self):
        assert rl.norm.mean(0.0, float('inf')) == 0.0

#-----------------------------------------------------------------------------#
# ---- NORM.VAR(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormVar:
    def test_01(self):
        assert rl.norm.var(0.0, 1.0) == sc.norm.var(0.0, 1.0)

    def test_02(self):
        assert rl.norm.var(1.0, 1.0) == sc.norm.var(1.0, 1.0)

    def test_03(self):
        assert rl.norm.var(0.0, 2.0) == sc.norm.var(0.0, 2.0)

    def test_04(self):
        assert rl.norm.var(5.0, 0.5) == sc.norm.var(5.0, 0.5)

    def test_05(self):
        assert rl.norm.var(-10.0, 1.0) == sc.norm.var(-10.0, 1.0)

    def test_06(self):
        assert rl.norm.var(1000.0, 10.0) == sc.norm.var(1000.0, 10.0)

    def test_07(self):
        assert rl.norm.var(0.0, 1e-6) == sc.norm.var(0.0, 1e-6)

    def test_08(self):
        assert rl.norm.var(0.0, 1e6) == sc.norm.var(0.0, 1e6)

    def test_09(self):
        assert rl.norm.var(3.7, 2.1) == sc.norm.var(3.7, 2.1)

    def test_10(self):
        for loc, scale in [(0.0, 1.0), (5.0, 2.0), (-3.0, 0.5)]:
            assert rl.norm.var(loc, scale) == scale ** 2

    def test_11(self):
        with pytest.raises(Exception):
            rl.norm.var(0.0, 0.0)

    def test_12(self):
        with pytest.raises(Exception):
            rl.norm.var(0.0, -1.0)

    def test_13(self):
        assert rl.norm.var(float('nan'), 1.0) == 1.0

    def test_14(self):
        with pytest.raises(Exception):
            rl.norm.var(0.0, float('nan'))

    def test_15(self):
        assert rl.norm.var(float('inf'), 1.0) == 1.0

    def test_16(self):
        assert rl.norm.var(0.0, float('inf')) == float('inf')

    def test_17(self):
        with pytest.raises(Exception):
            rl.norm.var(0.0, -float('inf'))

#-----------------------------------------------------------------------------#
# ---- NORM.STD(loc, scale)
#-----------------------------------------------------------------------------#
class TestNormStd:
    def test_01(self):
        assert rl.norm.std(0.0, 1.0) == sc.norm.std(0.0, 1.0)

    def test_02(self):
        assert rl.norm.std(1.0, 1.0) == sc.norm.std(1.0, 1.0)

    def test_03(self):
        assert rl.norm.std(0.0, 2.0) == sc.norm.std(0.0, 2.0)

    def test_04(self):
        assert rl.norm.std(5.0, 0.5) == sc.norm.std(5.0, 0.5)

    def test_05(self):
        assert rl.norm.std(-10.0, 1.0) == sc.norm.std(-10.0, 1.0)

    def test_06(self):
        assert rl.norm.std(1000.0, 10.0) == sc.norm.std(1000.0, 10.0)

    def test_07(self):
        assert rl.norm.std(0.0, 1e-6) == sc.norm.std(0.0, 1e-6)

    def test_08(self):
        assert rl.norm.std(0.0, 1e6) == sc.norm.std(0.0, 1e6)

    def test_09(self):
        assert rl.norm.std(3.7, 2.1) == sc.norm.std(3.7, 2.1)

    def test_10(self):
        for loc, scale in [(0.0, 1.0), (5.0, 2.0), (-3.0, 0.5)]:
            assert rl.norm.std(loc, scale) == scale

    def test_11(self):
        with pytest.raises(Exception):
            rl.norm.std(0.0, 0.0)

    def test_12(self):
        with pytest.raises(Exception):
            rl.norm.std(0.0, -1.0)

    def test_13(self):
        assert rl.norm.std(float('nan'), 1.0) == 1.0

    def test_14(self):
        with pytest.raises(Exception):
            rl.norm.std(0.0, float('nan'))

    def test_15(self):
        assert rl.norm.std(float('inf'), 1.0) == 1.0

    def test_16(self):
        assert rl.norm.std(0.0, float('inf')) == float('inf')

    def test_17(self):
        with pytest.raises(Exception):
            rl.norm.std(0.0, -float('inf'))

#-----------------------------------------------------------------------------#
# ---- NORM.INTERVAL(confidence, loc, scale)
#-----------------------------------------------------------------------------#
class TestNormInterval:
    def test_01(self):
        assert rl.norm.interval(0.95, 0.0, 1.0) == pytest.approx(sc.norm.interval(0.95, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        assert rl.norm.interval(0.90, 0.0, 1.0) == pytest.approx(sc.norm.interval(0.90, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        assert rl.norm.interval(0.80, 0.0, 1.0) == pytest.approx(sc.norm.interval(0.80, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.norm.interval(0.99, 0.0, 1.0) == pytest.approx(sc.norm.interval(0.99, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        assert rl.norm.interval(0.50, 0.0, 1.0) == pytest.approx(sc.norm.interval(0.50, 0.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        assert rl.norm.interval(0.95, 5.0, 1.0) == pytest.approx(sc.norm.interval(0.95, 5.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        assert rl.norm.interval(0.95, -3.0, 1.0) == pytest.approx(sc.norm.interval(0.95, -3.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.norm.interval(0.80, 100.0, 1.0) == sc.norm.interval(0.80, 100.0, 1.0)

    def test_09(self):
        assert rl.norm.interval(0.95, 0.0, 2.5) == pytest.approx(sc.norm.interval(0.95, 0.0, 2.5), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        assert rl.norm.interval(0.95, 0.0, 0.1) == pytest.approx(sc.norm.interval(0.95, 0.0, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        assert rl.norm.interval(0.95, 0.0, 100.0) == pytest.approx(sc.norm.interval(0.95, 0.0, 100.0), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        assert rl.norm.interval(0.95, 10.0, 3.0) == pytest.approx(sc.norm.interval(0.95, 10.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        assert rl.norm.interval(0.75, -5.0, 2.0) == pytest.approx(sc.norm.interval(0.75, -5.0, 2.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        assert rl.norm.interval(0.99, 50.0, 10.0) == pytest.approx(sc.norm.interval(0.99, 50.0, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        assert rl.norm.interval(0.0, 0.0, 1.0) == sc.norm.interval(0.0, 0.0, 1.0)

    def test_16(self):
        assert rl.norm.interval(1.0, 0.0, 1.0) == sc.norm.interval(1.0, 0.0, 1.0)

    def test_17(self):
        loc, scale = 7.0, 2.0
        lower, upper = rl.norm.interval(0.95, loc, scale)
        assert lower + upper == pytest.approx(2.0 * loc, abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        with pytest.raises(Exception):
            rl.norm.interval(-0.01, 0.0, 1.0)

    def test_19(self):
        with pytest.raises(Exception):
            rl.norm.interval(1.01, 0.0, 1.0)

    def test_20(self):
        with pytest.raises(Exception):
            rl.norm.interval(float("nan"), 0.0, 1.0)

    def test_21(self):
        with pytest.raises(Exception):
            rl.norm.interval(float("inf"), 0.0, 1.0)

    def test_22(self):
        with pytest.raises(Exception):
            rl.norm.interval("abc", 0.0, 1.0)

    def test_23(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, float("inf"), 1.0)

    def test_24(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, float("-inf"), 1.0)

    def test_25(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, float("nan"), 1.0)

    def test_26(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, "abc", 1.0)

    def test_27(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, 0.0, 0.0)

    def test_28(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, 0.0, -1.0)

    def test_29(self):
        assert rl.norm.interval(0.95, 0.0, float("inf")) == sc.norm.interval(0.95, 0.0, float("inf"))

    def test_30(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, 0.0, float("nan"))

    def test_31(self):
        with pytest.raises(Exception):
            rl.norm.interval(0.95, 0.0, "abc")

    def test_32(self):
        locs   = [0.0, 5.0, -3.0, 100.0]
        scales = [1.0, 2.0,  0.5,  10.0]
        for loc, scale in zip(locs, scales):
            result   = rl.norm.interval(0.95, loc, scale)
            expected = sc.norm.interval(0.95, loc, scale)
            assert result == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

    def test_33(self):
        rng = np.random.RandomState(42)
        for _ in range(200):
            confidence = rng.uniform(0.01, 0.99)
            loc = rng.uniform(-50.0, 50.0)
            scale = rng.uniform(0.1, 20.0)
            result = rl.norm.interval(confidence, loc, scale)
            expected = sc.norm.interval(confidence, loc, scale)
            assert result == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)
