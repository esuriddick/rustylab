#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
import polars as pl
from rustylab import expr, special as rl
import math
import numpy as np
import mpmath as mp
from scipy import special as sc

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6

#-----------------------------------------------------------------------------#
# ---- GAMMA(x)
#-----------------------------------------------------------------------------#
class Testgamma:
    def test_01(self):
        xs = np.array([0.001, 0.01, 0.1, 0.5, 1, 1.5, 2, 3.75, 5, 10, 20, 50, 100])
        outs = np.array([rl.gamma(x) for x in xs])
        refs = sc.gamma(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(0, 1000, 1000)
        outs = np.array([rl.gamma(x) for x in xs])
        refs = sc.gamma(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [100.5, 170, 171, 1000, 1e-6, 1e-10, 1e-15, 1e6, 1e10, 1e15, 1/3, 1/4, 2/3, 3/4, 5.5, 100.1]
        outs = np.array([])
        refs = np.array([])
        for x in xs:
            outs = np.append(outs, rl.gamma(x))
            refs = np.append(refs, sc.gamma(x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [-0.000001]:
            with pytest.raises(Exception):
                rl.gamma(x)

    def test_05(self):
        # Multiple Polars Series
        assert rl.gamma(pl.Series([2, 4])).to_list() == [rl.gamma(2), rl.gamma(4)]

        # Input Violations
        assert rl.gamma(pl.Series([1, -1])).to_list()[1] is None
        assert rl.gamma(pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.gamma(pl.Series([-1, None])).to_list())

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2]})
            .select(result = expr.special.gamma(pl.col("a")))
            .collect())["result"].to_list() == [rl.gamma(1), rl.gamma(2)]

#-----------------------------------------------------------------------------#
# ---- LGAMMA(x)
#-----------------------------------------------------------------------------#
class Testlgamma:
    def test_01(self):
        xs = np.array([0.1, 0.25, 0.499, 0.0001, 0.5, 0.499999, 0.500001, 1, 2, 1.5, 2.5, 5, 7.5, 9.999, 10, 20, 50, 100, 1000, 1e4, 1e6])
        outs = np.array([rl.lgamma(x) for x in xs])
        refs = sc.gammaln(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(0, 1000, 1000)
        outs = np.array([rl.lgamma(x) for x in xs])
        refs = sc.gammaln(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [1e-1, 1e-5, 1e-10, 1e-20, 1e1, 1e5, 1e10, 1e20, 100, 170, 171, 3.5, 10.5, 100.5, 1/3, 1/4, 2/3, 3/4, 1+1e-15, 100+1e-10]
        outs = np.array([])
        refs = np.array([])
        for x in xs:
            outs = np.append(outs, rl.lgamma(x))
            refs = np.append(refs, sc.gammaln(x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [-0.000001]:
            with pytest.raises(Exception):
                rl.lgamma(x)

    def test_05(self):
        # Multiple Polars Series
        assert rl.lgamma(pl.Series([2, 4])).to_list() == [rl.lgamma(2), rl.lgamma(4)]

        # Input Violations
        assert rl.lgamma(pl.Series([1, -1])).to_list()[1] is None
        assert rl.lgamma(pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.lgamma(pl.Series([-1, None])).to_list())

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2]})
            .select(result = expr.special.lgamma(pl.col("a")))
            .collect())["result"].to_list() == [rl.lgamma(1), rl.lgamma(2)]

#-----------------------------------------------------------------------------#
# ---- DIGAMMA(x)
#-----------------------------------------------------------------------------#
class Testdigamma:
    def test_01(self):
        xs = np.array([1e-300, 1e-8, 0.001, 0.1, 0.3, 0.4999, 0.5, 1, 1.5, 2.5, 3, 3.1,
                       7.5, 16, 32, 1e3, 1e6])
        outs = np.array([rl.digamma(x) for x in xs])
        refs = sc.digamma(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.array([2.147e9, 2.2e9, 1e10, 1e11, 1e13, 1e15, 1e17, 1e30, 1e300])
        outs = np.array([rl.digamma(x) for x in xs])
        refs = sc.digamma(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = np.random.RandomState(42).uniform(0, 1000, 1000)
        outs = np.array([rl.digamma(x) for x in xs])
        refs = sc.digamma(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        x0 = 1.4616321449683623
        assert rl.digamma(x0) == pytest.approx(float(mp.digamma(mp.mpf(x0))), abs=abs_thresh)
        assert rl.digamma(0.0) == -math.inf
        assert math.isnan(rl.digamma(math.nan))
        with pytest.raises(Exception):
            rl.digamma(-0.000001)

    def test_05(self):
        # Multiple Polars Series
        assert rl.digamma(pl.Series([2, 4])).to_list() == [rl.digamma(2), rl.digamma(4)]

        # Input Violations
        assert rl.digamma(pl.Series([1, -1])).to_list()[1] is None
        assert rl.digamma(pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.digamma(pl.Series([-1, None])).to_list())

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2]})
            .select(result = expr.special.digamma(pl.col("a")))
            .collect())["result"].to_list() == [rl.digamma(1), rl.digamma(2)]

#-----------------------------------------------------------------------------#
# ---- GAMMAINC(s, x, regularized)
#-----------------------------------------------------------------------------#
class Testgammainc_reg:
    def test_01(self):
        ss = np.array([0.1, 5, 1.5, 0.1, 0.1, 0.5, 1, 2, 5, 100, 1000, 2, 5, 1, 1])
        xs = np.array([0.5, 1000, 2.5, 1, 0, 0, 0, 1e-6, 1e-6, 100, 1000, 1e6, 1e6, 1, 10])
        outs = np.array([rl.gammainc(s, x, True) for (s, x) in zip(ss, xs)])
        refs = sc.gammainc(ss, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        ss = np.random.RandomState(42).uniform(1e-10, 1000, 1000)
        xs = np.random.RandomState(101).uniform(1e-10, 1000, 1000)
        outs = np.array([rl.gammainc(s, x, True) for (s, x) in zip(ss, xs)])
        refs = sc.gammainc(ss, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        ss = [1e-10, 1e6, 1, 1, 10, 1, 1e3, 1e-10, 1e3, 1, 0.5, 1e10, 1e-3]
        xs = [1, 1e6, 1e-10, 1e3, 10, 1e6, 1, 1e-10, 1e3, 1, 1, 1e-10, 1e3]
        outs = np.array([])
        refs = np.array([])
        for s in ss:
            for x in xs:
                outs = np.append(outs, rl.gammainc(s, x, True))
                refs = np.append(refs, sc.gammainc(s, x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for s in [-0.000001, 0]:
            with pytest.raises(Exception):
                rl.gamainc(s, 1)

    def test_05(self):
        for x in [-0.000001]:
            with pytest.raises(Exception):
                rl.gamainc(1, x)

    def test_06(self):
        # Multiple Polars Series
        assert rl.gammainc(pl.Series([1, 2]), 3).to_list() == [rl.gammainc(1, 3), rl.gammainc(2, 3)]
        assert rl.gammainc(2.0, pl.Series([3, 5])).to_list() == [rl.gammainc(2, 3), rl.gammainc(2, 5)]
        assert rl.gammainc(pl.Series([1, 2]), pl.Series([3, 5])).to_list() == [rl.gammainc(1, 3), rl.gammainc(2, 5)]

        # Input Violations
        assert rl.gammainc(pl.Series([1, 0]), 3).to_list()[1] is None
        assert rl.gammainc(3, pl.Series([1, -1])).to_list()[1] is None
        assert rl.gammainc(pl.Series([1, None]), 3).to_list()[1] is None
        assert rl.gammainc(3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.gammainc(pl.Series([0, None]), pl.Series([1, None])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gammainc(pl.Series([1, 2, 3]), pl.Series([1, 2]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 5]})
            .select(result = expr.special.gammainc(pl.col("a"), pl.col("b")))
            .collect())["result"].to_list() == [rl.gammainc(1, 3), rl.gammainc(2, 5)]

class Testgammainc_nonreg:
    def test_01(self):
        ss = np.array([0.1, 5, 1.5, 0.1, 0.1, 0.5, 1, 2, 5, 100, 1000, 2, 5, 1, 1])
        xs = np.array([0.5, 1000, 2.5, 1, 0, 0, 0, 1e-6, 1e-6, 100, 1000, 1e6, 1e6, 1, 10])
        outs = np.array([rl.gammainc(s, x, False) for (s, x) in zip(ss, xs)])
        refs = sc.gammainc(ss, xs)  * sc.gamma(ss)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        ss = np.random.RandomState(42).uniform(1e-10, 171.5, 1000)
        xs = np.random.RandomState(101).uniform(1e-10, 1000, 1000)
        outs = np.array([rl.gammainc(s, x, False) for (s, x) in zip(ss, xs)])
        refs = sc.gammainc(ss, xs) * sc.gamma(ss)
        nonzero = refs != 0.0
        assert np.all(outs[nonzero] == pytest.approx(refs[nonzero], abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs[~nonzero] == pytest.approx(refs[~nonzero], abs=abs_thresh))

    def test_03(self):
        ss = np.array([1e-10, 171.5, 1, 1, 10, 1, 160, 1e-10, 160, 1, 0.5, 171.123, 1e-3])
        xs = np.array([1, 1e6, 1e-10, 1e3, 10, 1e6, 1, 1e-10, 1e3, 1, 1, 1e-10, 1e3])
        outs = np.array([])
        refs = np.array([])
        for s in ss:
            for x in xs:
                outs = np.append(outs, rl.gammainc(s, x, False))
                refs = np.append(refs, float(mp.gammainc(s, 0, x, regularized = False)))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for s in [-0.000001, 0]:
            with pytest.raises(Exception):
                rl.gamainc(s, 1, False)

    def test_05(self):
        for x in [-0.000001]:
            with pytest.raises(Exception):
                rl.gamainc(1, x, False)

    def test_06(self):
        # Multiple Polars Series
        assert rl.gammainc(pl.Series([1, 2]), 3, False).to_list() == [rl.gammainc(1, 3, False), rl.gammainc(2, 3, False)]
        assert rl.gammainc(2.0, pl.Series([3, 5]), False).to_list() == [rl.gammainc(2, 3, False), rl.gammainc(2, 5, False)]
        assert rl.gammainc(pl.Series([1, 2]), pl.Series([3, 5]), False).to_list() == [rl.gammainc(1, 3, False), rl.gammainc(2, 5, False)]

        # Input Violations
        assert rl.gammainc(pl.Series([1, 0]), 3, False).to_list()[1] is None
        assert rl.gammainc(3, pl.Series([1, -1]), False).to_list()[1] is None
        assert rl.gammainc(pl.Series([1, None]), 3, False).to_list()[1] is None
        assert rl.gammainc(3, pl.Series([1, None]), False).to_list()[1] is None
        assert all(x is None for x in rl.gammainc(pl.Series([0, None]), pl.Series([1, None]), False).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gammainc(pl.Series([1, 2, 3]), pl.Series([1, 2]), False)

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 5]})
            .select(result = expr.special.gammainc(pl.col("a"), pl.col("b"), False))
            .collect())["result"].to_list() == [rl.gammainc(1, 3, False), rl.gammainc(2, 5, False)]

#-----------------------------------------------------------------------------#
# ---- GAMMAINCC(s, x, regularized)
#-----------------------------------------------------------------------------#
class Testgammaincc_reg:
    def test_01(self):
        ss = np.array([0.1, 5, 1.5, 0.1, 0.1, 0.5, 1, 2, 5, 100, 1000, 2, 5, 1, 1])
        xs = np.array([0.5, 1000, 2.5, 1, 0, 0, 0, 1e-6, 1e-6, 100, 1000, 1e6, 1e6, 1, 10])
        outs = np.array([rl.gammaincc(s, x, True) for (s, x) in zip(ss, xs)])
        refs = sc.gammaincc(ss, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        ss = np.random.RandomState(42).uniform(1e-10, 1000, 1000)
        xs = np.random.RandomState(101).uniform(1e-10, 1000, 1000)
        outs = np.array([rl.gammaincc(s, x, True) for (s, x) in zip(ss, xs)])
        refs = sc.gammaincc(ss, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        ss = np.array([1e-10, 1e6, 1, 1, 10, 1, 1e3, 1e-10, 1e3, 1, 0.5, 1e10, 1e-3])
        xs = np.array([1, 1e6, 1e-10, 1e3, 10, 1e6, 1, 1e-10, 1e3, 1, 1, 1e-10, 1e3])
        outs = np.array([])
        refs = np.array([])
        for s in ss:
            for x in xs:
                outs = np.append(outs, rl.gammaincc(s, x, True))
                refs = np.append(refs, sc.gammaincc(s, x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for s in [-0.000001, 0]:
            with pytest.raises(Exception):
                rl.gammaincc(s, 1)

    def test_05(self):
        for x in [-0.000001]:
            with pytest.raises(Exception):
                rl.gammaincc(1, x)

    def test_06(self):
        # Multiple Polars Series
        assert rl.gammaincc(pl.Series([1, 2]), 3).to_list() == [rl.gammaincc(1, 3), rl.gammaincc(2, 3)]
        assert rl.gammaincc(2.0, pl.Series([3, 5])).to_list() == [rl.gammaincc(2, 3), rl.gammaincc(2, 5)]
        assert rl.gammaincc(pl.Series([1, 2]), pl.Series([3, 5])).to_list() == [rl.gammaincc(1, 3), rl.gammaincc(2, 5)]

        # Input Violations
        assert rl.gammaincc(pl.Series([1, 0]), 3).to_list()[1] is None
        assert rl.gammaincc(3, pl.Series([1, -1])).to_list()[1] is None
        assert rl.gammaincc(pl.Series([1, None]), 3).to_list()[1] is None
        assert rl.gammaincc(3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.gammaincc(pl.Series([0, None]), pl.Series([1, None])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gammaincc(pl.Series([1, 2, 3]), pl.Series([1, 2]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 5]})
            .select(result = expr.special.gammaincc(pl.col("a"), pl.col("b")))
            .collect())["result"].to_list() == [rl.gammaincc(1, 3), rl.gammaincc(2, 5)]

class Testgammaincc_nonreg:
    def test_01(self):
        ss = np.array([0.1, 5, 1.5, 0.1, 0.1, 0.5, 1, 2, 5, 100, 1000, 2, 5, 1, 1])
        xs = np.array([0.5, 1000, 2.5, 1, 0, 0, 0, 1e-6, 1e-6, 100, 1000, 1e6, 1e6, 1, 10])
        outs = np.array([rl.gammaincc(s, x, False) for (s, x) in zip(ss, xs)])
        refs = sc.gammaincc(ss, xs)  * sc.gamma(ss)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        ss = np.random.RandomState(42).uniform(1e-10, 171.5, 1000)
        xs = np.random.RandomState(101).uniform(1e-10, 1000, 1000)
        outs = np.array([rl.gammaincc(s, x, False) for (s, x) in zip(ss, xs)])
        refs = sc.gammaincc(ss, xs) * sc.gamma(ss)
        nonzero = refs != 0.0
        assert np.all(outs[nonzero] == pytest.approx(refs[nonzero], abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs[~nonzero] == pytest.approx(refs[~nonzero], abs=abs_thresh))

    def test_03(self):
        ss = np.array([1e-10, 171.5, 1, 1, 10, 1, 160, 1e-10, 160, 1, 0.5, 171.123, 1e-3])
        xs = np.array([1, 1e6, 1e-10, 1e3, 10, 1e6, 1, 1e-10, 1e3, 1, 1, 1e-10, 1e3])
        outs = np.array([])
        refs = np.array([])
        for s in ss:
            for x in xs:
                outs = np.append(outs, rl.gammaincc(s, x, False))
                refs = np.append(refs, sc.gammaincc(s, x) * sc.gamma(s))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for s in [-0.000001, 0]:
            with pytest.raises(Exception):
                rl.gammaincc(s, 1, False)

    def test_05(self):
        for x in [-0.000001]:
            with pytest.raises(Exception):
                rl.gammaincc(1, x, False)

    def test_06(self):
        # Multiple Polars Series
        assert rl.gammaincc(pl.Series([1, 2]), 3, False).to_list() == [rl.gammaincc(1, 3, False), rl.gammaincc(2, 3, False)]
        assert rl.gammaincc(2.0, pl.Series([3, 5]), False).to_list() == [rl.gammaincc(2, 3, False), rl.gammaincc(2, 5, False)]
        assert rl.gammaincc(pl.Series([1, 2]), pl.Series([3, 5]), False).to_list() == [rl.gammaincc(1, 3, False), rl.gammaincc(2, 5, False)]

        # Input Violations
        assert rl.gammaincc(pl.Series([1, 0]), 3, False).to_list()[1] is None
        assert rl.gammaincc(3, pl.Series([1, -1]), False).to_list()[1] is None
        assert rl.gammaincc(pl.Series([1, None]), 3, False).to_list()[1] is None
        assert rl.gammaincc(3, pl.Series([1, None]), False).to_list()[1] is None
        assert all(x is None for x in rl.gammaincc(pl.Series([0, None]), pl.Series([1, None]), False).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gammaincc(pl.Series([1, 2, 3]), pl.Series([1, 2]), False)

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 5]})
            .select(result = expr.special.gammaincc(pl.col("a"), pl.col("b"), False))
            .collect())["result"].to_list() == [rl.gammaincc(1, 3, False), rl.gammaincc(2, 5, False)]

class Testgammaincinv:
    def test_01(self):
        As  = np.array([2,   5,   0.5, 0.1, 20,    1.5, 10,  3,   100, 0.01, 25,   0.5, 100,  10,  25,  0.02, 1e4, 0.3, 2.5, 123  ])
        ys  = np.array([0.5, 0.3, 0.6, 0.9, 0.001, 0.2, 0.99,0.7, 0.5, 0.5,  0.51, 0.2, 0.01, 0.3, 0.7, 0.4,  0.5, 0.8, 0.4, 0.789])
        outs = np.array([rl.gammaincinv(a, y) for a, y in zip(As, ys)])
        refs = sc.gammaincinv(As, ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        As  = np.random.RandomState(42).uniform(0.00001, 1000, 1000)
        ys  = np.random.RandomState(404).uniform(0.00001, 0.99999, 1000)
        outs = np.array([rl.gammaincinv(a, y) for a, y in zip(As, ys)])
        refs = sc.gammaincinv(As, ys)
        interior = np.isfinite(refs) & (refs > 0.0)
        assert np.all(outs[interior] == pytest.approx(refs[interior], abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        As   = np.array([0.5, 1, 2, 5, 10, 25, 100, 0.1, 1e-4, 0.1, 1e-4, 2e-4, 5e-4])
        ys   = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99999, 0.5, 0.00001, 0.9, 0.5, 0.5])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for y in ys:
                outs = np.append(outs, rl.gammaincinv(a, y))
                refs = np.append(refs, sc.gammaincinv(a, y))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        As    = np.array([2, 5, 0.5, 0.1, 20, 1.5, 10, 3, 100, 25, 0.5, 10, 25, 0.3, 2.5, 123])
        ys    = np.array([0.5, 0.3, 0.6, 0.9, 0.001, 0.2, 0.99, 0.7, 0.5, 0.51, 0.2, 0.3, 0.7, 0.8, 0.4, 0.789])
        xs    = np.array([rl.gammaincinv(a, y) for a, y in zip(As, ys)])
        backs = np.array([rl.gammainc(a, x, True) for a, x in zip(As, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))
 
    def test_05(self):
        As    = np.random.RandomState(7).uniform(0.5, 50, 500)
        ys    = np.random.RandomState(9).uniform(0.05, 0.95, 500)
        xs    = np.array([rl.gammaincinv(a, y) for a, y in zip(As, ys)])
        backs = np.array([rl.gammainc(a, x, True) for a, x in zip(As, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))
 
    def test_06(self):
        As     = np.array([0.5, 1, 2, 3, 5, 10, 25, 100, 0.1, 50])
        ys     = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.05])
        lower  = np.array([rl.gammaincinv(a, y)        for a, y in zip(As, ys)])
        upper  = np.array([rl.gammainccinv(a, 1.0 - y) for a, y in zip(As, ys)])
        assert np.all(lower == pytest.approx(upper, abs=abs_thresh, rel=rel_thresh))
 
    def test_07(self):
        ys   = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.001, 1e-10])
        outs = np.array([rl.gammaincinv(1.0, y) for y in ys])
        refs = sc.gammaincinv(np.ones_like(ys), ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs == pytest.approx(-np.log1p(-ys), abs=abs_thresh, rel=rel_thresh))
 
    def test_08(self):
        As   = np.array([0.5, 1, 2, 5, 10, 50, 200])
        ys   = np.array([1e-15, 1e-12, 1e-8, 1e-4, 1 - 1e-8, 1 - 1e-12])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for y in ys:
                outs = np.append(outs, rl.gammaincinv(a, y))
                refs = np.append(refs, sc.gammaincinv(a, y))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_09(self):
        for a in [0.5, 1, 2, 10, 100]:
            assert rl.gammaincinv(a, 0.0) == 0.0
            assert rl.gammaincinv(a, 1.0) == np.inf
 
    def test_10(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                rl.gammaincinv(a, 0.5)
 
    def test_11(self):
        for y in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                rl.gammaincinv(1, y)

    def test_12(self):
        # Multiple Polars Series
        assert rl.gammaincinv(pl.Series([1, 2]), 0.5).to_list() == [rl.gammaincinv(1, 0.5), rl.gammaincinv(2, 0.5)]
        assert rl.gammaincinv(2.0, pl.Series([0.25, 0.75])).to_list() == [rl.gammaincinv(2, 0.25), rl.gammaincinv(2, 0.75)]
        assert rl.gammaincinv(pl.Series([1, 2]), pl.Series([0.25, 0.75])).to_list() == [rl.gammaincinv(1, 0.25), rl.gammaincinv(2, 0.75)]

        # Input Violations
        assert rl.gammaincinv(pl.Series([1, 0]), 0.5).to_list()[1] is None
        assert rl.gammaincinv(3, pl.Series([0.5, -1])).to_list()[1] is None
        assert rl.gammaincinv(pl.Series([1, None]), 0.5).to_list()[1] is None
        assert rl.gammaincinv(3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.gammaincinv(pl.Series([0, None]), pl.Series([0.5, None])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gammaincinv(pl.Series([1, 2, 3]), pl.Series([1, 2]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "y": [0.25, 0.75]})
            .select(result = expr.special.gammaincinv(pl.col("a"), pl.col("y")))
            .collect())["result"].to_list() == [rl.gammaincinv(1, 0.25), rl.gammaincinv(2, 0.75)]

#-----------------------------------------------------------------------------#
# ---- GAMMAINCCINV(a, y)
#-----------------------------------------------------------------------------#
class Testgammainccinv:
    def test_01(self):
        As  = np.array([2,   5,   0.5, 0.1, 20,    1.5, 10,  3,   100, 0.01, 25,   0.5, 100,  10,  25,  0.02, 1e4, 0.3, 2.5, 123  ])
        ys  = np.array([0.5, 0.3, 0.6, 0.9, 0.001, 0.2, 0.99,0.7, 0.5, 0.5,  0.51, 0.2, 0.01, 0.3, 0.7, 0.4,  0.5, 0.8, 0.4, 0.789])
        outs = np.array([rl.gammainccinv(a, y) for a, y in zip(As, ys)])
        refs = sc.gammainccinv(As, ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_02(self):
        As  = np.random.RandomState(42).uniform(0.00001, 1000, 1000)
        ys  = np.random.RandomState(404).uniform(0.00001, 0.99999, 1000)
        outs = np.array([rl.gammainccinv(a, y) for a, y in zip(As, ys)])
        refs = sc.gammainccinv(As, ys)
        interior = np.isfinite(refs) & (refs > 0.0)
        assert np.all(outs[interior] == pytest.approx(refs[interior], abs=abs_thresh, rel=rel_thresh))
 
    def test_03(self):
        As   = np.array([0.5, 1, 2, 5, 10, 25, 100, 0.1, 1e-4, 0.1, 1e-4, 2e-4, 5e-4])
        ys   = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99999, 0.5, 0.00001, 0.9, 0.5, 0.5])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for y in ys:
                outs = np.append(outs, rl.gammainccinv(a, y))
                refs = np.append(refs, sc.gammainccinv(a, y))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_04(self):
        As    = np.array([2, 5, 0.5, 0.1, 20, 1.5, 10, 3, 100, 25, 0.5, 10, 25, 0.3, 2.5, 123])
        ys    = np.array([0.5, 0.3, 0.6, 0.9, 0.001, 0.2, 0.99, 0.7, 0.5, 0.51, 0.2, 0.3, 0.7, 0.8, 0.4, 0.789])
        xs    = np.array([rl.gammainccinv(a, y) for a, y in zip(As, ys)])
        backs = np.array([rl.gammaincc(a, x, True) for a, x in zip(As, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))
 
    def test_05(self):
        As    = np.random.RandomState(7).uniform(0.5, 50, 500)
        ys    = np.random.RandomState(9).uniform(0.05, 0.95, 500)
        xs    = np.array([rl.gammainccinv(a, y) for a, y in zip(As, ys)])
        backs = np.array([rl.gammaincc(a, x, True) for a, x in zip(As, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))
 
    def test_06(self):
        As     = np.array([0.5, 1, 2, 3, 5, 10, 25, 100, 0.1, 50])
        ys     = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.05])
        upper  = np.array([rl.gammainccinv(a, y)       for a, y in zip(As, ys)])
        lower  = np.array([rl.gammaincinv(a, 1.0 - y)  for a, y in zip(As, ys)])
        assert np.all(upper == pytest.approx(lower, abs=abs_thresh, rel=rel_thresh))
 
    def test_07(self):
        ys   = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.001, 1e-10])
        outs = np.array([rl.gammainccinv(1.0, y) for y in ys])
        refs = sc.gammainccinv(np.ones_like(ys), ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
        assert np.all(outs == pytest.approx(-np.log(ys), abs=abs_thresh, rel=rel_thresh))
 
    def test_08(self):
        As   = np.array([0.5, 1, 2, 5, 10, 50, 200])
        ys   = np.array([1e-15, 1e-12, 1e-8, 1e-4, 1 - 1e-8, 1 - 1e-12])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for y in ys:
                outs = np.append(outs, rl.gammainccinv(a, y))
                refs = np.append(refs, sc.gammainccinv(a, y))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))
 
    def test_09(self):
        for a in [0.5, 1, 2, 10, 100]:
            assert rl.gammainccinv(a, 0.0) == np.inf
            assert rl.gammainccinv(a, 1.0) == 0.0
 
    def test_10(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                rl.gammainccinv(a, 0.5)
 
    def test_11(self):
        for y in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                rl.gammainccinv(1, y)

    def test_12(self):
        # Multiple Polars Series
        assert rl.gammainccinv(pl.Series([1, 2]), 0.5).to_list() == [rl.gammainccinv(1, 0.5), rl.gammainccinv(2, 0.5)]
        assert rl.gammainccinv(2.0, pl.Series([0.25, 0.75])).to_list() == [rl.gammainccinv(2, 0.25), rl.gammainccinv(2, 0.75)]
        assert rl.gammainccinv(pl.Series([1, 2]), pl.Series([0.25, 0.75])).to_list() == [rl.gammainccinv(1, 0.25), rl.gammainccinv(2, 0.75)]

        # Input Violations
        assert rl.gammainccinv(pl.Series([1, 0]), 0.5).to_list()[1] is None
        assert rl.gammainccinv(3, pl.Series([0.5, -1])).to_list()[1] is None
        assert rl.gammainccinv(pl.Series([1, None]), 0.5).to_list()[1] is None
        assert rl.gammainccinv(3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.gammainccinv(pl.Series([0, None]), pl.Series([0.5, None])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.gammainccinv(pl.Series([1, 2, 3]), pl.Series([1, 2]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "y": [0.25, 0.75]})
            .select(result = expr.special.gammainccinv(pl.col("a"), pl.col("y")))
            .collect())["result"].to_list() == [rl.gammainccinv(1, 0.25), rl.gammainccinv(2, 0.75)]

#-----------------------------------------------------------------------------#
# ---- BETA(a, b)
#-----------------------------------------------------------------------------#
class Testbeta:
    def test_01(self):
        As = np.array([2, 0.5, 1, 0.0001, 1000, 0.1, 1000, 0.000001, 1e6, 1e-3,  0.5])
        Bs = np.array([3, 0.5, 1, 0.0001, 1000, 1000, 0.1, 0.000001, 1e6, 1e12, 1e17])
        outs = np.array([rl.beta(a, b) for (a, b) in zip(As, Bs)])
        refs = sc.beta(As, Bs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As = np.random.RandomState(42).uniform(1e-10, 1000, 1000)
        Bs = np.random.RandomState(101).uniform(1e-10, 1000, 1000)
        outs = np.array([rl.beta(a, b) for (a, b) in zip(As, Bs)])
        refs = sc.beta(As, Bs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As = np.array([10**(-6), 1, 10**(-6), 10**6, 1, 10**6, 0.1, 10, 0.5, 10**(-10)])
        Bs = np.array([1, 10**(-6), 10**(-6), 1, 10**6, 10**6, 10, 0.1, 1, 1])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                outs = np.append(outs, rl.beta(a, b))
                refs = np.append(refs, float(mp.beta(a, b)))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                assert rl.beta(a, 1)

    def test_05(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                assert rl.beta(1, b)

    def test_06(self):
        # Multiple Polars Series
        assert rl.beta(pl.Series([1, 2]), 3).to_list() == [rl.beta(1, 3), rl.beta(2, 3)]
        assert rl.beta(2.0, pl.Series([3, 5])).to_list() == [rl.beta(2, 3), rl.beta(2, 5)]
        assert rl.beta(pl.Series([1, 2]), pl.Series([3, 5])).to_list() == [rl.beta(1, 3), rl.beta(2, 5)]

        # Input Violations
        assert rl.beta(pl.Series([1, 0]), 3).to_list()[1] is None
        assert rl.beta(3, pl.Series([1, 0])).to_list()[1] is None
        assert rl.beta(pl.Series([1, None]), 3).to_list()[1] is None
        assert rl.beta(3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.beta(pl.Series([0, None]), pl.Series([1, None])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.beta(pl.Series([1, 2, 3]), pl.Series([1, 2]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 5]})
            .select(result = expr.special.beta(pl.col("a"), pl.col("b")))
            .collect())["result"].to_list() == [rl.beta(1, 3), rl.beta(2, 5)]

#-----------------------------------------------------------------------------#
# ---- LBETA(a, b)
#-----------------------------------------------------------------------------#
class Testlbeta:
    def test_01(self):
        As = np.array([2, 0.5, 1, 0.0001, 1000, 0.1, 1000, 0.000001, 1e6, 1e-3,  0.5])
        Bs = np.array([3, 0.5, 1, 0.0001, 1000, 1000, 0.1, 0.000001, 1e6, 1e12, 1e17])
        outs = np.array([rl.lbeta(a, b) for (a, b) in zip(As, Bs)])
        refs = sc.betaln(As, Bs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As = np.random.RandomState(42).uniform(1e-10, 1000, 1000)
        Bs = np.random.RandomState(101).uniform(1e-10, 1000, 1000)
        outs = np.array([rl.lbeta(a, b) for (a, b) in zip(As, Bs)])
        refs = sc.betaln(As, Bs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As = np.array([10**(-6), 1, 10**(-6), 10**6, 1, 10**6, 0.1, 10, 0.5, 10**(-10)])
        Bs = np.array([1, 10**(-6), 10**(-6), 1, 10**6, 10**6, 10, 0.1, 1, 1])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                outs = np.append(outs, rl.lbeta(a, b))
                refs = np.append(refs, float(mp.log(mp.beta(a, b))))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                assert rl.lbeta(a, 1)

    def test_05(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                assert rl.lbeta(1, b)

    def test_06(self):
        # Multiple Polars Series
        assert rl.lbeta(pl.Series([1, 2]), 20).to_list() == [rl.lbeta(1, 20), rl.lbeta(2, 20)]
        assert rl.lbeta(1, pl.Series([20, 30])).to_list() == [rl.lbeta(1, 20), rl.lbeta(1, 30)]
        assert rl.lbeta(pl.Series([1, 2]), pl.Series([20, 30])).to_list() == [rl.lbeta(1, 20), rl.lbeta(2, 30)]

        # Input Violations
        assert rl.lbeta(pl.Series([1, 0]), 3).to_list()[1] is None
        assert rl.lbeta(3, pl.Series([1, 0])).to_list()[1] is None
        assert rl.lbeta(pl.Series([1, None]), 3).to_list()[1] is None
        assert rl.lbeta(3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.lbeta(pl.Series([0, None]), pl.Series([1, None])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.lbeta(pl.Series([1, 2, 3]), pl.Series([1, 2]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 3]})
            .select(result = expr.special.lbeta(pl.col("a"), pl.col("b")))
            .collect())["result"].to_list() == [rl.lbeta(1, 3), rl.lbeta(2, 3)]

#-----------------------------------------------------------------------------#
# ---- BETAINC(a, b, x, regularized)
#-----------------------------------------------------------------------------#
class Testbetainc_reg:
    def test_01(self):
        As = np.array([1, 1, 0.5, 2, 5, 3, 0.1, 10, 20, 0.01, 100, 0.5, 100, 25, 1e-6, 1e6, 25, 10, 10, 25, 25, 1e5, 1e4, 1025, 1000, 0.5, 1, 2.5, 123, 101, 1e8, 1e10, 3e10])
        Bs = np.array([1, 1, 0.5, 3, 2, 3, 0.1, 20, 10, 0.01, 100, 100, 0.5, 25, 1e-6, 1e6+1, 25, 5, 5, 25, 25, 1e5+1, 1e4+1, 1000, 1000, 5, 20, 3, 456, 404, 1e8+1, 1e10+1, 3e10+1])
        xs = np.array([0, 1, 0.5, 0.5, 0.3, 0.7, 0.9, 0.99, 0.01, 0.5, 0.5, 0.99, 0.01, 0.51, 0.5, 0.5, 0.49, 0.7, 0.3, 0.7, 0.3, 0.5, 0.5, 0.345, 0.49, 0.2, 0.1, 0.4, 0.789, 0.1337, 0.5, 0.5, 0.5])
        outs = np.array([rl.betainc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        refs = sc.betainc(As, Bs, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As = np.random.RandomState(42).uniform(0.0001, 1000, 1000)
        Bs = np.random.RandomState(101).uniform(0.0001, 1000, 1000)
        xs = np.random.RandomState(404).uniform(0, 1, 1000)
        outs = np.array([rl.betainc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        refs = sc.betainc(As, Bs, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As = np.array([10**(-10), 10**6, 0.1, 1, 1, 1, 0.3, 2, 10**(-12), 10**6])
        Bs = np.array([10**(-10), 10**6, 100, 1, 1, 100, 0.7, 3, 1, 1])
        xs = np.array([0.5, 10**(-16), 1 - 10**(-16), 10**(-6)])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                for x in xs:
                    outs = np.append(outs, rl.betainc(a, b, x, True))
                    refs = np.append(refs, sc.betainc(a, b, x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betainc(a, 1, 0.5, True)

    def test_05(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betainc(1, b, 0.5, True)

    def test_06(self):
        for x in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                assert rl.betainc(1, 1, x, True)

    def test_07(self):
        # Multiple Polars Series
        assert rl.betainc(pl.Series([1, 2]), 20, 0.25).to_list() == [rl.betainc(1, 20, 0.25), rl.betainc(2, 20, 0.25)]
        assert rl.betainc(1, pl.Series([20, 30]), 0.25).to_list() == [rl.betainc(1, 20, 0.25), rl.betainc(1, 30, 0.25)]
        assert rl.betainc(1, 20, pl.Series([0.25, 0.75])).to_list() == [rl.betainc(1, 20, 0.25), rl.betainc(1, 20, 0.75)]
        assert rl.betainc(pl.Series([1, 2]), pl.Series([20, 30]), pl.Series([0.25, 0.75])).to_list() == [rl.betainc(1, 20, 0.25), rl.betainc(2, 30, 0.75)]

        # Input Violations
        assert rl.betainc(pl.Series([1, 0]), 3, 0.25).to_list()[1] is None
        assert rl.betainc(3, pl.Series([1, 0]), 0.25).to_list()[1] is None
        assert rl.betainc(3, 3, pl.Series([1, -1])).to_list()[1] is None
        assert rl.betainc(pl.Series([1, None]), 3, 0.25).to_list()[1] is None
        assert rl.betainc(3, pl.Series([1, None]), 0.25).to_list()[1] is None
        assert rl.betainc(3, 3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.betainc(pl.Series([0, None]), pl.Series([1, None]), pl.Series([0.25, 0.75])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.betainc(pl.Series([1, 2, 3]), pl.Series([1, 2]), pl.Series([0.25, 0.75]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 3], "x": [0.25, 0.75]})
            .select(result = expr.special.betainc(pl.col("a"), pl.col("b"), pl.col("x")))
            .collect())["result"].to_list() == [rl.betainc(1, 3, 0.25), rl.betainc(2, 3, 0.75)]

class Testbetainc_nonreg:
    def test_01(self):
        As = np.array([1, 1, 0.5, 2, 5, 3, 0.1, 10, 20, 0.01, 100, 0.5, 100, 25, 1e-6, 1e6, 25, 10, 10, 25, 25, 1e5, 1e4, 1025, 1000, 0.5, 1, 2.5, 123, 101, 1e8, 1e10, 3e10])
        Bs = np.array([1, 1, 0.5, 3, 2, 3, 0.1, 20, 10, 0.01, 100, 100, 0.5, 25, 1e-6, 1e6+1, 25, 5, 5, 25, 25, 1e5+1, 1e4+1, 1000, 1000, 5, 20, 3, 456, 404, 1e8+1, 1e10+1, 3e10+1])
        xs = np.array([0, 1, 0.5, 0.5, 0.3, 0.7, 0.9, 0.99, 0.01, 0.5, 0.5, 0.99, 0.01, 0.51, 0.5, 0.5, 0.49, 0.7, 0.3, 0.7, 0.3, 0.5, 0.5, 0.345, 0.49, 0.2, 0.1, 0.4, 0.789, 0.1337, 0.5, 0.5, 0.5])
        outs = np.array([rl.betainc(a, b, x, False) for a, b, x in zip(As, Bs, xs)])
        refs = sc.betainc(As, Bs, xs) * sc.beta(As, Bs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As = np.random.RandomState(42).uniform(0.0001, 1000, 1000)
        Bs = np.random.RandomState(101).uniform(0.0001, 1000, 1000)
        xs = np.random.RandomState(404).uniform(0, 1, 1000)
        outs = np.array([rl.betainc(a, b, x, False) for a, b, x in zip(As, Bs, xs)])
        refs = sc.betainc(As, Bs, xs) * sc.beta(As, Bs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As = np.array([1**(-10), 1**10, 0.1, 1, 1, 1, 0.3, 2, 1**(-12), 1**10])
        Bs = np.array([1**(-10), 1**10, 100, 1, 1, 100, 0.7, 3, 1, 1])
        xs = np.array([0.5, 1**(-6), 1 - 1**(6), 1**(-6)])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                for x in xs:
                    outs = np.append(outs, rl.betainc(a, b, x, False))
                    refs = np.append(refs, float(mp.betainc(a, b, 0, x, False)))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betainc(a, 1, 0.5, False)

    def test_05(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betainc(1, b, 0.5, False)

    def test_06(self):
        for x in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                assert rl.betainc(1, 1, x, False)

    def test_07(self):
        # Multiple Polars Series
        assert rl.betainc(pl.Series([1, 2]), 20, 0.25, False).to_list() == [rl.betainc(1, 20, 0.25, False), rl.betainc(2, 20, 0.25, False)]
        assert rl.betainc(1, pl.Series([20, 30]), 0.25, False).to_list() == [rl.betainc(1, 20, 0.25, False), rl.betainc(1, 30, 0.25, False)]
        assert rl.betainc(1, 20, pl.Series([0.25, 0.75]), False).to_list() == [rl.betainc(1, 20, 0.25, False), rl.betainc(1, 20, 0.75, False)]
        assert rl.betainc(pl.Series([1, 2]), pl.Series([20, 30]), pl.Series([0.25, 0.75]), False).to_list() == [rl.betainc(1, 20, 0.25, False), rl.betainc(2, 30, 0.75, False)]

        # Input Violations
        assert rl.betainc(pl.Series([1, 0]), 3, 0.25, False).to_list()[1] is None
        assert rl.betainc(3, pl.Series([1, 0]), 0.25, False).to_list()[1] is None
        assert rl.betainc(3, 3, pl.Series([1, -1]), False).to_list()[1] is None
        assert rl.betainc(pl.Series([1, None]), 3, 0.25, False).to_list()[1] is None
        assert rl.betainc(3, pl.Series([1, None]), 0.25, False).to_list()[1] is None
        assert rl.betainc(3, 3, pl.Series([1, None]), False).to_list()[1] is None
        assert all(x is None for x in rl.betainc(pl.Series([0, None]), pl.Series([1, None]), pl.Series([0.25, 0.75]), False).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.betainc(pl.Series([1, 2, 3]), pl.Series([1, 2]), pl.Series([0.25, 0.75]), False)

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 3], "x": [0.25, 0.75]})
            .select(result = expr.special.betainc(pl.col("a"), pl.col("b"), pl.col("x"), False))
            .collect())["result"].to_list() == [rl.betainc(1, 3, 0.25, False), rl.betainc(2, 3, 0.75, False)]

#-----------------------------------------------------------------------------#
# ---- BETAINCC(a, b, x, regularized)
#-----------------------------------------------------------------------------#
class Testbetaincc_reg:
    def test_01(self):
        As = np.array([1, 1, 0.5, 2, 5, 3, 0.1, 10, 20, 0.01, 100, 0.5, 100, 25, 1e-6, 1e6, 25, 10, 10, 25, 25, 1e5, 1e4, 1025, 1000, 0.5, 1, 2.5, 123, 101, 1e8, 1e10, 3e10])
        Bs = np.array([1, 1, 0.5, 3, 2, 3, 0.1, 20, 10, 0.01, 100, 100, 0.5, 25, 1e-6, 1e6+1, 25, 5, 5, 25, 25, 1e5+1, 1e4+1, 1000, 1000, 5, 20, 3, 456, 404, 1e8+1, 1e10+1, 3e10+1])
        xs = np.array([0, 1, 0.5, 0.5, 0.3, 0.7, 0.9, 0.99, 0.01, 0.5, 0.5, 0.99, 0.01, 0.51, 0.5, 0.5, 0.49, 0.7, 0.3, 0.7, 0.3, 0.5, 0.5, 0.345, 0.49, 0.2, 0.1, 0.4, 0.789, 0.1337, 0.5, 0.5, 0.5])
        outs = np.array([rl.betaincc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        refs = sc.betaincc(As, Bs, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As = np.random.RandomState(42).uniform(0.0001, 1000, 1000)
        Bs = np.random.RandomState(101).uniform(0.0001, 1000, 1000)
        xs = np.random.RandomState(404).uniform(0, 1, 1000)
        outs = np.array([rl.betaincc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        refs = sc.betaincc(As, Bs, xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As = np.array([10**(-10), 10**6, 0.1, 1, 1, 1, 0.3, 2, 10**(-12), 10**6])
        Bs = np.array([10**(-10), 10**6, 100, 1, 1, 100, 0.7, 3, 1, 1])
        xs = np.array([0.5, 10**(-16), 1 - 10**(-16), 10**(-6)])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                for x in xs:
                    outs = np.append(outs, rl.betaincc(a, b, x, True))
                    refs = np.append(refs, sc.betaincc(a, b, x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betaincc(a, 1, 0.5, True)

    def test_05(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betaincc(1, b, 0.5, True)

    def test_06(self):
        for x in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                assert rl.betaincc(1, 1, x, True)

    def test_07(self):
        # Multiple Polars Series
        assert rl.betaincc(pl.Series([1, 2]), 20, 0.25).to_list() == [rl.betaincc(1, 20, 0.25), rl.betaincc(2, 20, 0.25)]
        assert rl.betaincc(1, pl.Series([20, 30]), 0.25).to_list() == [rl.betaincc(1, 20, 0.25), rl.betaincc(1, 30, 0.25)]
        assert rl.betaincc(1, 20, pl.Series([0.25, 0.75])).to_list() == [rl.betaincc(1, 20, 0.25), rl.betaincc(1, 20, 0.75)]
        assert rl.betaincc(pl.Series([1, 2]), pl.Series([20, 30]), pl.Series([0.25, 0.75])).to_list() == [rl.betaincc(1, 20, 0.25), rl.betaincc(2, 30, 0.75)]

        # Input Violations
        assert rl.betaincc(pl.Series([1, 0]), 3, 0.25).to_list()[1] is None
        assert rl.betaincc(3, pl.Series([1, 0]), 0.25).to_list()[1] is None
        assert rl.betaincc(3, 3, pl.Series([1, -1])).to_list()[1] is None
        assert rl.betaincc(pl.Series([1, None]), 3, 0.25).to_list()[1] is None
        assert rl.betaincc(3, pl.Series([1, None]), 0.25).to_list()[1] is None
        assert rl.betaincc(3, 3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.betaincc(pl.Series([0, None]), pl.Series([1, None]), pl.Series([0.25, 0.75])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.betaincc(pl.Series([1, 2, 3]), pl.Series([1, 2]), pl.Series([0.25, 0.75]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 3], "x": [0.25, 0.75]})
            .select(result = expr.special.betaincc(pl.col("a"), pl.col("b"), pl.col("x")))
            .collect())["result"].to_list() == [rl.betaincc(1, 3, 0.25), rl.betaincc(2, 3, 0.75)]

def betaincc_nonreg_exact(a, b, x, dps=40):
    with mp.workdps(dps):
        return float(mp.betainc(mp.mpf(a), mp.mpf(b), mp.mpf(x), mp.mpf(1), regularized=False))

class Testbetaincc_nonreg:
    def test_01(self):
        As = np.array([1, 1, 0.5, 2, 5, 3, 0.1, 10, 20, 0.01, 100, 0.5, 100, 25, 1e-6, 1e6, 25, 10, 10, 25, 25, 1e5, 1e4, 1025, 1000, 0.5, 1, 2.5, 123, 101, 1e8, 1e10, 3e10])
        Bs = np.array([1, 1, 0.5, 3, 2, 3, 0.1, 20, 10, 0.01, 100, 100, 0.5, 25, 1e-6, 1e6+1, 25, 5, 5, 25, 25, 1e5+1, 1e4+1, 1000, 1000, 5, 20, 3, 456, 404, 1e8+1, 1e10+1, 3e10+1])
        xs = np.array([0, 1, 0.5, 0.5, 0.3, 0.7, 0.9, 0.99, 0.01, 0.5, 0.5, 0.99, 0.01, 0.51, 0.5, 0.5, 0.49, 0.7, 0.3, 0.7, 0.3, 0.5, 0.5, 0.345, 0.49, 0.2, 0.1, 0.4, 0.789, 0.1337, 0.5, 0.5, 0.5])
        outs = np.array([rl.betaincc(a, b, x, False) for a, b, x in zip(As, Bs, xs)])
        refs = sc.betaincc(As, Bs, xs) * sc.beta(As, Bs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As = np.random.RandomState(42).uniform(0.0001, 1000, 1000)
        Bs = np.random.RandomState(101).uniform(0.0001, 1000, 1000)
        xs = np.random.RandomState(404).uniform(0, 1, 1000)
        outs = np.array([rl.betaincc(a, b, x, False) for a, b, x in zip(As, Bs, xs)])
        refs = np.array([betaincc_nonreg_exact(a, b, x) for a, b, x in zip(As, Bs, xs)])
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As = np.array([1**(-10), 1**10, 0.1, 1, 1, 1, 0.3, 2, 1**(-12), 1**10])
        Bs = np.array([1**(-10), 1**10, 100, 1, 1, 100, 0.7, 3, 1, 1])
        xs = np.array([0.5, 1**(-6), 1 - 1**(6), 1**(-6)])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                for x in xs:
                    outs = np.append(outs, rl.betaincc(a, b, x, False))
                    refs = np.append(refs, sc.betaincc(a, b, x) * sc.beta(a, b))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betaincc(a, 1, 0.5, False)

    def test_05(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                assert rl.betaincc(1, b, 0.5, False)

    def test_06(self):
        for x in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                assert rl.betaincc(1, 1, x, False)

    def test_07(self):
        # Multiple Polars Series
        assert rl.betaincc(pl.Series([1, 2]), 20, 0.25, False).to_list() == [rl.betaincc(1, 20, 0.25, False), rl.betaincc(2, 20, 0.25, False)]
        assert rl.betaincc(1, pl.Series([20, 30]), 0.25, False).to_list() == [rl.betaincc(1, 20, 0.25, False), rl.betaincc(1, 30, 0.25, False)]
        assert rl.betaincc(1, 20, pl.Series([0.25, 0.75]), False).to_list() == [rl.betaincc(1, 20, 0.25, False), rl.betaincc(1, 20, 0.75, False)]
        assert rl.betaincc(pl.Series([1, 2]), pl.Series([20, 30]), pl.Series([0.25, 0.75]), False).to_list() == [rl.betaincc(1, 20, 0.25, False), rl.betaincc(2, 30, 0.75, False)]

        # Input Violations
        assert rl.betaincc(pl.Series([1, 0]), 3, 0.25, False).to_list()[1] is None
        assert rl.betaincc(3, pl.Series([1, 0]), 0.25, False).to_list()[1] is None
        assert rl.betaincc(3, 3, pl.Series([1, -1]), False).to_list()[1] is None
        assert rl.betaincc(pl.Series([1, None]), 3, 0.25, False).to_list()[1] is None
        assert rl.betaincc(3, pl.Series([1, None]), 0.25, False).to_list()[1] is None
        assert rl.betaincc(3, 3, pl.Series([1, None]), False).to_list()[1] is None
        assert all(x is None for x in rl.betaincc(pl.Series([0, None]), pl.Series([1, None]), pl.Series([0.25, 0.75]), False).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.betaincc(pl.Series([1, 2, 3]), pl.Series([1, 2]), pl.Series([0.25, 0.75]), False)

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 3], "x": [0.25, 0.75]})
            .select(result = expr.special.betaincc(pl.col("a"), pl.col("b"), pl.col("x"), False))
            .collect())["result"].to_list() == [rl.betaincc(1, 3, 0.25, False), rl.betaincc(2, 3, 0.75, False)]

#-----------------------------------------------------------------------------#
# ---- BETAINCINV(a, b, y)
#-----------------------------------------------------------------------------#
class Testbetaincinv:
    def test_01(self):
        As  = np.array([2,   5,   0.5, 0.1, 20,    1.5, 10,  3,   100,  0.01, 25,   0.5, 100,   10,  25,   1e-4, 1e4,  0.3, 2.5,  123  ])
        Bs  = np.array([3,   2,   0.5, 100, 10,    5,   20,  3,   100,  0.01, 25,   5,   0.5,   5,   25,   1e-4, 1e4,  0.7, 3,    456  ])
        ys  = np.array([0.5, 0.3, 0.6, 0.9, 0.001, 0.2, 0.99,0.7, 0.5,  0.5, 0.51, 0.2, 0.01,  0.3, 0.7,  0.5,  0.5,  0.8, 0.4,  0.789])
        outs = np.array([rl.betaincinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        refs = sc.betaincinv(As, Bs, ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As  = np.random.RandomState(42).uniform(0.0001, 1000, 1000)
        Bs  = np.random.RandomState(101).uniform(0.0001, 1000, 1000)
        ys  = np.random.RandomState(404).uniform(0.001, 0.99999, 1000)
        outs = np.array([rl.betaincinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        refs = sc.betaincinv(As, Bs, ys)
        interior = (refs > 0.0) & (refs < 1.0)
        assert np.all(outs[interior] == pytest.approx(refs[interior], abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As   = np.array([0.5, 1, 2, 5, 10, 25, 100, 0.1])
        Bs   = np.array([0.5, 1, 2, 5, 10, 25, 100, 100])
        ys   = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99999])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                for y in ys:
                    outs = np.append(outs, rl.betaincinv(a, b, y))
                    refs = np.append(refs, sc.betaincinv(a, b, y))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        As    = np.array([2, 5, 0.5, 0.1, 20, 1.5, 10, 3, 100, 25, 0.5, 10, 25, 0.3, 2.5, 123])
        Bs    = np.array([3, 2, 0.5, 100, 10, 5,   20, 3, 100, 25, 5,   5,  25, 0.7, 3,   456])
        ys    = np.array([0.5, 0.3, 0.6, 0.9, 0.001, 0.2, 0.99, 0.7, 0.5, 0.51, 0.2, 0.3, 0.7, 0.8, 0.4, 0.789])
        xs    = np.array([rl.betaincinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        backs = np.array([rl.betainc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))

    def test_05(self):
        As    = np.random.RandomState(7).uniform(0.5, 50, 500)
        Bs    = np.random.RandomState(8).uniform(0.5, 50, 500)
        ys    = np.random.RandomState(9).uniform(0.05, 0.95, 500)
        xs    = np.array([rl.betaincinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        backs = np.array([rl.betainc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))

    def test_06(self):
        As  = np.array([2, 5, 0.5, 10, 0.1, 20, 3, 100, 25, 1.5])
        Bs  = np.array([3, 2, 0.5, 20, 100, 10, 3, 100, 25, 5  ])
        ys  = np.array([0.5, 0.3, 0.6, 0.99, 0.9, 0.001, 0.7, 0.5, 0.51, 0.2])
        direct     = np.array([rl.betaincinv(a, b, y)       for a, b, y in zip(As, Bs, ys)])
        complement = np.array([rl.betaincinv(b, a, 1.0 - y) for a, b, y in zip(As, Bs, ys)])
        assert np.all(direct + complement == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh))

    def test_07(self):
        As   = np.array([0.5, 1, 2, 5, 10, 20, 100, 0.1, 0.05, 1000])
        ys   = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.001, 0.5, 0.5, 0.5])
        outs = np.array([rl.betaincinv(a, 1.0, y) for a, y in zip(As, ys)])
        refs = sc.betaincinv(As, np.ones_like(As), ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_08(self):
        Bs   = np.array([0.5, 1, 2, 5, 10, 20, 100, 0.1, 0.05, 1000])
        ys   = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.001, 0.5, 0.5, 0.5])
        outs = np.array([rl.betaincinv(1.0, b, y) for b, y in zip(Bs, ys)])
        refs = sc.betaincinv(np.ones_like(Bs), Bs, ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_09(self):
        for a, b in [(1, 1), (2, 3), (0.5, 0.5), (10, 5), (100, 100)]:
            assert rl.betaincinv(a, b, 0.0) == 0.0
            assert rl.betaincinv(a, b, 1.0) == 1.0

    def test_10(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                rl.betaincinv(a, 1, 0.5)

    def test_11(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                rl.betaincinv(1, b, 0.5)

    def test_12(self):
        for y in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                rl.betaincinv(1, 1, y)

    def test_13(self):
        # Multiple Polars Series
        assert rl.betaincinv(pl.Series([1, 2]), 20, 0.25).to_list() == [rl.betaincinv(1, 20, 0.25), rl.betaincinv(2, 20, 0.25)]
        assert rl.betaincinv(1, pl.Series([20, 30]), 0.25).to_list() == [rl.betaincinv(1, 20, 0.25), rl.betaincinv(1, 30, 0.25)]
        assert rl.betaincinv(1, 20, pl.Series([0.25, 0.75])).to_list() == [rl.betaincinv(1, 20, 0.25), rl.betaincinv(1, 20, 0.75)]
        assert rl.betaincinv(pl.Series([1, 2]), pl.Series([20, 30]), pl.Series([0.25, 0.75])).to_list() == [rl.betaincinv(1, 20, 0.25), rl.betaincinv(2, 30, 0.75)]

        # Input Violations
        assert rl.betaincinv(pl.Series([1, 0]), 3, 0.25).to_list()[1] is None
        assert rl.betaincinv(3, pl.Series([1, 0]), 0.25).to_list()[1] is None
        assert rl.betaincinv(3, 3, pl.Series([1, -1])).to_list()[1] is None
        assert rl.betaincinv(pl.Series([1, None]), 3, 0.25).to_list()[1] is None
        assert rl.betaincinv(3, pl.Series([1, None]), 0.25).to_list()[1] is None
        assert rl.betaincinv(3, 3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.betaincinv(pl.Series([0, None]), pl.Series([1, None]), pl.Series([0.25, 0.75])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.betaincinv(pl.Series([1, 2, 3]), pl.Series([1, 2]), pl.Series([0.25, 0.75]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 3], "x": [0.25, 0.75]})
            .select(result = expr.special.betaincinv(pl.col("a"), pl.col("b"), pl.col("x")))
            .collect())["result"].to_list() == [rl.betaincinv(1, 3, 0.25), rl.betaincinv(2, 3, 0.75)]

#-----------------------------------------------------------------------------#
# ---- BETAINCCINV(a, b, y)
#-----------------------------------------------------------------------------#
class Testbetainccinv:
    def test_01(self):
        As  = np.array([2,   5,   0.5, 0.1, 20,    1.5, 10,  3,   100,  0.01, 25,   0.5, 100,   10,  25,   1e-4, 1e4,  0.3, 2.5,  123  ])
        Bs  = np.array([3,   2,   0.5, 100, 10,    5,   20,  3,   100,  0.01, 25,   5,   0.5,   5,   25,   1e-4, 1e4,  0.7, 3,    456  ])
        ys  = np.array([0.5, 0.3, 0.6, 0.9, 0.001, 0.2, 0.99,0.7, 0.5,  0.5, 0.51, 0.2, 0.01,  0.3, 0.7,  0.5,  0.5,  0.8, 0.4,  0.789])
        outs = np.array([rl.betainccinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        refs = sc.betainccinv(As, Bs, ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        As  = np.random.RandomState(42).uniform(0.0001, 1000, 1000)
        Bs  = np.random.RandomState(101).uniform(0.0001, 1000, 1000)
        ys  = np.random.RandomState(404).uniform(0.001, 0.99999, 1000)
        outs = np.array([rl.betainccinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        refs = sc.betainccinv(As, Bs, ys)
        interior = (refs > 0.0) & (refs < 1.0)
        assert np.all(outs[interior] == pytest.approx(refs[interior], abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        As   = np.array([0.5, 1, 2, 5, 10, 25, 100, 0.1])
        Bs   = np.array([0.5, 1, 2, 5, 10, 25, 100, 100])
        ys   = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99999])
        outs = np.array([])
        refs = np.array([])
        for a in As:
            for b in Bs:
                for y in ys:
                    outs = np.append(outs, rl.betainccinv(a, b, y))
                    refs = np.append(refs, sc.betainccinv(a, b, y))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        As    = np.array([2, 5, 0.5, 0.1, 20, 1.5, 10, 3, 100, 25, 0.5, 10, 25, 0.3, 2.5, 123])
        Bs    = np.array([3, 2, 0.5, 100, 10, 5,   20, 3, 100, 25, 5,   5,  25, 0.7, 3,   456])
        ys    = np.array([0.5, 0.3, 0.6, 0.1, 0.001, 0.2, 0.99, 0.7, 0.5, 0.51, 0.2, 0.3, 0.7, 0.8, 0.4, 0.789])
        xs    = np.array([rl.betainccinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        backs = np.array([rl.betaincc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))

    def test_05(self):
        As    = np.random.RandomState(7).uniform(0.5, 50, 500)
        Bs    = np.random.RandomState(8).uniform(0.5, 50, 500)
        ys    = np.random.RandomState(9).uniform(0.05, 0.95, 500)
        xs    = np.array([rl.betainccinv(a, b, y) for a, b, y in zip(As, Bs, ys)])
        backs = np.array([rl.betaincc(a, b, x, True) for a, b, x in zip(As, Bs, xs)])
        assert np.all(backs == pytest.approx(ys, abs=abs_thresh, rel=rel_thresh))

    def test_06(self):
        As  = np.array([2, 5, 0.5, 10, 0.1, 20, 3, 100, 25, 1.5])
        Bs  = np.array([3, 2, 0.5, 20, 100, 10, 3, 100, 25, 5  ])
        ys  = np.array([0.5, 0.3, 0.6, 0.99, 0.9, 0.001, 0.7, 0.5, 0.51, 0.2])
        direct     = np.array([rl.betainccinv(a, b, y)       for a, b, y in zip(As, Bs, ys)])
        complement = np.array([rl.betainccinv(b, a, 1.0 - y) for a, b, y in zip(As, Bs, ys)])
        assert np.all(direct + complement == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh))

    def test_07(self):
        As   = np.array([0.5, 1, 2, 5, 10, 20, 100, 0.1, 0.05, 1000])
        ys   = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.001, 0.5, 0.5, 0.5])
        outs = np.array([rl.betainccinv(a, 1.0, y) for a, y in zip(As, ys)])
        refs = sc.betainccinv(As, np.ones_like(As), ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_08(self):
        Bs   = np.array([0.5, 1, 2, 5, 10, 20, 100, 0.1, 0.05, 1000])
        ys   = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.001, 0.5, 0.5, 0.5])
        outs = np.array([rl.betainccinv(1.0, b, y) for b, y in zip(Bs, ys)])
        refs = sc.betainccinv(np.ones_like(Bs), Bs, ys)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_09(self):
        for a, b in [(1, 1), (2, 3), (0.5, 0.5), (10, 5), (100, 100)]:
            assert rl.betainccinv(a, b, 0.0) == 1.0
            assert rl.betainccinv(a, b, 1.0) == 0.0

    def test_10(self):
        for a in [0, -1]:
            with pytest.raises(Exception):
                rl.betainccinv(a, 1, 0.5)

    def test_11(self):
        for b in [0, -1]:
            with pytest.raises(Exception):
                rl.betainccinv(1, b, 0.5)

    def test_12(self):
        for y in [-0.0001, 1.0001]:
            with pytest.raises(Exception):
                rl.betainccinv(1, 1, y)

    def test_13(self):
        # Multiple Polars Series
        assert rl.betainccinv(pl.Series([1, 2]), 20, 0.25).to_list() == [rl.betainccinv(1, 20, 0.25), rl.betainccinv(2, 20, 0.25)]
        assert rl.betainccinv(1, pl.Series([20, 30]), 0.25).to_list() == [rl.betainccinv(1, 20, 0.25), rl.betainccinv(1, 30, 0.25)]
        assert rl.betainccinv(1, 20, pl.Series([0.25, 0.75])).to_list() == [rl.betainccinv(1, 20, 0.25), rl.betainccinv(1, 20, 0.75)]
        assert rl.betainccinv(pl.Series([1, 2]), pl.Series([20, 30]), pl.Series([0.25, 0.75])).to_list() == [rl.betainccinv(1, 20, 0.25), rl.betainccinv(2, 30, 0.75)]

        # Input Violations
        assert rl.betainccinv(pl.Series([1, 0]), 3, 0.25).to_list()[1] is None
        assert rl.betainccinv(3, pl.Series([1, 0]), 0.25).to_list()[1] is None
        assert rl.betainccinv(3, 3, pl.Series([1, -1])).to_list()[1] is None
        assert rl.betainccinv(pl.Series([1, None]), 3, 0.25).to_list()[1] is None
        assert rl.betainccinv(3, pl.Series([1, None]), 0.25).to_list()[1] is None
        assert rl.betainccinv(3, 3, pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.betainccinv(pl.Series([0, None]), pl.Series([1, None]), pl.Series([0.25, 0.75])).to_list())

        # Length of inputs mismatch
        with pytest.raises(ValueError, match="lengths don't match"):
            rl.betainccinv(pl.Series([1, 2, 3]), pl.Series([1, 2]), pl.Series([0.25, 0.75]))

        # Expressions
        assert (pl.LazyFrame({"a": [1, 2], "b": [3, 3], "x": [0.25, 0.75]})
            .select(result = expr.special.betainccinv(pl.col("a"), pl.col("b"), pl.col("x")))
            .collect())["result"].to_list() == [rl.betainccinv(1, 3, 0.25), rl.betainccinv(2, 3, 0.75)]

#-----------------------------------------------------------------------------#
# ---- FACTORIAL(n)
#-----------------------------------------------------------------------------#
class Testfactorial:
    def test_01(self):
        xs = np.array([0, 1, 5, 10, 20, 50, 100, 170])
        outs = np.array([rl.factorial(x) for x in xs])
        refs = sc.factorial(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).randint(0, 200, 1000)
        outs = np.array([rl.factorial(x) for x in xs])
        refs = sc.factorial(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        for x in [-1, 0.5, -0.5]:
            with pytest.raises(Exception):
                rl.factorial(x)

    def test_04(self):
        # Multiple Polars Series
        assert rl.factorial(pl.Series([2, 4])).to_list() == [rl.factorial(2), rl.factorial(4)]

        # Input Violations
        assert rl.factorial(pl.Series([1, -1])).to_list()[1] is None
        assert rl.factorial(pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.factorial(pl.Series([-1, None])).to_list())

        # Expressions
        assert (pl.LazyFrame({"n": [1, 2]})
            .select(result = expr.special.factorial(pl.col("n")))
            .collect())["result"].to_list() == [rl.factorial(1), rl.factorial(2)]

#-----------------------------------------------------------------------------#
# ---- LFACTORIAL(n)
#-----------------------------------------------------------------------------#
class Testlfactorial:
    def test_01(self):
        xs = np.array([0, 1, 5, 10, 20, 50, 100, 170, 500])
        outs = np.array([rl.lfactorial(x) for x in xs])
        refs = sc.gammaln(xs + 1)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).randint(1, 1000, 1000)
        outs = np.array([rl.lfactorial(x) for x in xs])
        refs = sc.gammaln(xs + 1)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [2, 10e2, 10e3, 10e4, 10e5, 10e6, 10e7, 10e8, 10e9, 1754]
        outs = np.array([])
        refs = np.array([])
        for x in xs:
            outs = np.append(outs, rl.lfactorial(x))
            refs = np.append(refs, sc.gammaln(x + 1))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        for x in [-1, 0.5, -0.5]:
            with pytest.raises(Exception):
                rl.lfactorial(x)

    def test_05(self):
        # Multiple Polars Series
        assert rl.lfactorial(pl.Series([2, 4])).to_list() == [rl.lfactorial(2), rl.lfactorial(4)]

        # Input Violations
        assert rl.lfactorial(pl.Series([1, -1])).to_list()[1] is None
        assert rl.lfactorial(pl.Series([1, None])).to_list()[1] is None
        assert all(x is None for x in rl.lfactorial(pl.Series([-1, None])).to_list())

        # Expressions
        assert (pl.LazyFrame({"n": [1, 2]})
            .select(result = expr.special.lfactorial(pl.col("n")))
            .collect())["result"].to_list() == [rl.lfactorial(1), rl.lfactorial(2)]

#-----------------------------------------------------------------------------#
# ---- ERROR FUNCTION(n)
#-----------------------------------------------------------------------------#
class Testerf:
    def test_01(self):
        xs = np.array([0, -0, 1e-10, -1e-10, 0.1, -0.1, 0.5, -0.5, 1, -1, 2, -2, 5, -5, 10, -10, 1e-300, -1e-300, 0.35, 0.46875, 0.469, 0.467, 3.9, 4, 4.1, 6, 7, 8, 9, 1e-11])
        outs = np.array([rl.erf(x) for x in xs])
        refs = sc.erf(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(-1000, 1000, 1000)
        outs = np.array([rl.erf(x) for x in xs])
        refs = sc.erf(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [1e-5, -1e-5, 1e5, -1e5, 100, -100, 1e6, -1e6, 3, -3, 4, -4, 1+1e-15, 10+1e-10, 1/np.sqrt(2), np.sqrt(2), np.sqrt(math.pi / 2)]
        outs = np.array([])
        refs = np.array([])
        for x in xs:
            outs = np.append(outs, rl.erf(x))
            refs = np.append(refs, sc.erf(x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        # Multiple Polars Series
        assert rl.erf(pl.Series([2, 4])).to_list() == [rl.erf(2), rl.erf(4)]

        # Expressions
        assert (pl.LazyFrame({"x": [1, 2]})
            .select(result = expr.special.erf(pl.col("x")))
            .collect())["result"].to_list() == [rl.erf(1), rl.erf(2)]

class Testerfc:
    def test_01(self):
        xs = np.array([0, -0, 1e-10, -1e-10, 0.1, -0.1, 0.5, -0.5, 1, -1, 2, -2, 5, -5, 10, -10, 1e-300, -1e-300, 0.35, 0.46875, 0.469, 0.467, 3.9, 4, 4.1, 6, 7, 8, 9, 1e-11])
        outs = np.array([rl.erfc(x) for x in xs])
        refs = sc.erfc(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(-1000, 1000, 1000)
        outs = np.array([rl.erfc(x) for x in xs])
        refs = sc.erfc(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [1e-5, -1e-5, 1e5, -1e5, 100, -100, 1e6, -1e6, 3, -3, 4, -4, 1+1e-15, 10+1e-10, 1/np.sqrt(2), np.sqrt(2), np.sqrt(math.pi / 2)]
        outs = np.array([])
        refs = np.array([])
        for x in xs:
            outs = np.append(outs, rl.erfc(x))
            refs = np.append(refs, sc.erfc(x))
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_04(self):
        # Multiple Polars Series
        assert rl.erfc(pl.Series([2, 4])).to_list() == [rl.erfc(2), rl.erfc(4)]

        # Expressions
        assert (pl.LazyFrame({"x": [1, 2]})
            .select(result = expr.special.erfc(pl.col("x")))
            .collect())["result"].to_list() == [rl.erfc(1), rl.erfc(2)]

#-----------------------------------------------------------------------------#
# ---- LOGIT(x)
#-----------------------------------------------------------------------------#
class Testlogit:
    def test_01(self):
        xs = np.array([1e-300, 1e-100, 1e-15, 1e-10, 1e-5, 0.001, 0.01, 0.1, 0.25, 0.2999, 0.3, 0.3001,
                       0.4, 0.49, 0.5, 0.51, 0.6, 0.6499, 0.65, 0.6501, 0.75, 0.9, 0.99, 0.999,
                       1 - 1e-5, 1 - 1e-10, 1 - 1e-15])
        outs = np.array([rl.logit(x) for x in xs])
        refs = sc.logit(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(0, 1, 1000)
        outs = np.array([rl.logit(x) for x in xs])
        refs = sc.logit(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        # Near 0.5 ln(x/(1-x)) cancels
        xs = [0.5 + 1e-15, 0.5 - 1e-15, 0.5 + 1e-10, 0.5 - 1e-10, 0.5 + 1e-5, 0.5 - 1e-5,
              np.nextafter(0.3, 0), 0.3, 0.65, np.nextafter(0.65, 1), 1e-300, 1 - 2**-53]
        with mp.workdps(50):
            refs = [float(mp.log(mp.mpf(x) / (1 - mp.mpf(x)))) for x in xs]
        outs = [rl.logit(x) for x in xs]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.logit(0.0) == -math.inf
        assert rl.logit(-0.0) == -math.inf
        assert rl.logit(1.0) == math.inf
        assert rl.logit(0.5) == 0.0
        assert math.isnan(rl.logit(math.nan))

        # Antisymmetry: logit(1 - x) = -logit(x)
        xs = np.random.RandomState(7).uniform(0.5, 1, 100)
        assert np.all(np.array([rl.logit(1 - x) for x in xs])
                      == pytest.approx(-np.array([rl.logit(x) for x in xs]), abs=abs_thresh, rel=rel_thresh))

        for x in [-0.000001, 1.000001, -math.inf, math.inf]:
            with pytest.raises(ValueError):
                rl.logit(x)

    def test_05(self):
        # Multiple Polars Series
        assert rl.logit(pl.Series([0.25, 0.75])).to_list() == [rl.logit(0.25), rl.logit(0.75)]

        # Input Violations
        assert rl.logit(pl.Series([0.5, 2])).to_list()[1] is None
        assert rl.logit(pl.Series([0.5, None])).to_list()[1] is None
        assert all(x is None for x in rl.logit(pl.Series([-1, None])).to_list())

        # Expressions
        assert (pl.LazyFrame({"x": [0.25, 0.75]})
            .select(result = expr.special.logit(pl.col("x")))
            .collect())["result"].to_list() == [rl.logit(0.25), rl.logit(0.75)]

#-----------------------------------------------------------------------------#
# ---- EXPIT(x)
#-----------------------------------------------------------------------------#
class Testexpit:
    def test_01(self):
        xs = np.array([-700, -100, -40, -36, -20, -10, -5, -1, -0.5, -1e-5, -1e-15, -1e-300,
                       0, 1e-300, 1e-15, 1e-5, 0.5, 1, 5, 10, 20, 36, 40, 100, 700])
        outs = np.array([rl.expit(x) for x in xs])
        refs = sc.expit(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(-50, 50, 1000)
        outs = np.array([rl.expit(x) for x in xs])
        refs = sc.expit(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [-708, -500, -100, -37, -20, -1e-5, np.nextafter(0, -1), -1e-300, 1e-300,
              np.nextafter(0, 1), 1e-5, 20, 37]
        with mp.workdps(50):
            refs = [float(1 / (1 + mp.exp(-mp.mpf(x)))) for x in xs]
        outs = [rl.expit(x) for x in xs]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.expit(0.0) == 0.5
        assert rl.expit(-0.0) == 0.5
        assert rl.expit(math.inf) == 1.0
        assert rl.expit(-math.inf) == 0.0
        assert rl.expit(40.0) == 1.0
        assert rl.expit(-740.0) > 0.0  # subnormal, where 1/(1 + e^(-x)) flushes to 0
        assert math.isnan(rl.expit(math.nan))

        # Symmetry: expit(-x) = 1 - expit(x)
        xs = np.random.RandomState(7).uniform(-20, 20, 100)
        assert np.all(np.array([rl.expit(-x) for x in xs])
                      == pytest.approx(1 - np.array([rl.expit(x) for x in xs]), abs=abs_thresh, rel=rel_thresh))

        # Inverse of logit: logit(expit(x)) = x
        xs = np.random.RandomState(11).uniform(-5, 5, 100)
        assert np.all(np.array([rl.logit(rl.expit(x)) for x in xs])
                      == pytest.approx(xs, abs=abs_thresh, rel=rel_thresh))

    def test_05(self):
        # Multiple Polars Series
        assert rl.expit(pl.Series([-1.0, 1.0])).to_list() == [rl.expit(-1.0), rl.expit(1.0)]

        # Missing Values
        assert rl.expit(pl.Series([0.5, None])).to_list()[1] is None
        assert all(x is None for x in rl.expit(pl.Series([None, None], dtype=pl.Float64)).to_list())

        # Expressions
        assert (pl.LazyFrame({"x": [-1.0, 1.0]})
            .select(result = expr.special.expit(pl.col("x")))
            .collect())["result"].to_list() == [rl.expit(-1.0), rl.expit(1.0)]


#-----------------------------------------------------------------------------#
# ---- LOG_EXPIT(x)
#-----------------------------------------------------------------------------#
class Testlog_expit:
    def test_01(self):
        xs = np.array([-800, -700, -100, -40, -36, -20, -10, -5, -1, -0.5, -1e-5, -1e-15, -1e-300,
                       0, 1e-300, 1e-15, 1e-5, 0.5, 1, 5, 10, 20, 36, 40, 100, 700])
        outs = np.array([rl.log_expit(x) for x in xs])
        refs = sc.log_expit(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_02(self):
        xs = np.random.RandomState(42).uniform(-50, 50, 1000)
        outs = np.array([rl.log_expit(x) for x in xs])
        refs = sc.log_expit(xs)
        assert np.all(outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh))

    def test_03(self):
        xs = [20, 37, 40, 100, 500, 700]
        with mp.workdps(50):
            refs = [float(-mp.log1p(mp.exp(-mp.mpf(x)))) for x in xs]
        outs = [rl.log_expit(x) for x in xs]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

        # Around 0 and in the negative tail
        xs = [-1000, -745, -708, -100, -37, -20, -1e-5, np.nextafter(0, -1), -1e-300, 1e-300,
              np.nextafter(0, 1), 1e-5]
        with mp.workdps(50):
            refs = [float(-mp.log1p(mp.exp(-mp.mpf(x)))) for x in xs]
        outs = [rl.log_expit(x) for x in xs]
        assert outs == pytest.approx(refs, abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        assert rl.log_expit(0.0) == pytest.approx(-math.log(2), abs=0, rel=rel_thresh)
        assert rl.log_expit(-0.0) == pytest.approx(-math.log(2), abs=0, rel=rel_thresh)
        assert rl.log_expit(-math.inf) == -math.inf
        assert rl.log_expit(math.inf) == 0.0 and math.copysign(1.0, rl.log_expit(math.inf)) == -1.0
        assert rl.log_expit(-800.0) == -800.0          # ln(expit(x)) would give -inf
        assert -1e-17 < rl.log_expit(40.0) < 0.0       # ln(expit(x)) would give 0
        assert rl.log_expit(745.0) < 0.0               # subnormal -e^(-745)
        assert math.isnan(rl.log_expit(math.nan))

        # Consistency with expit where expit is representable: exp(log_expit(x)) = expit(x)
        xs = np.random.RandomState(7).uniform(-30, 30, 100)
        assert np.all(np.array([math.exp(rl.log_expit(x)) for x in xs])
                      == pytest.approx(np.array([rl.expit(x) for x in xs]), abs=abs_thresh, rel=rel_thresh))

        # Log-odds identity: log_expit(x) - log_expit(-x) = x
        xs = np.random.RandomState(11).uniform(-20, 20, 100)
        assert np.all(np.array([rl.log_expit(x) - rl.log_expit(-x) for x in xs])
                      == pytest.approx(xs, abs=abs_thresh, rel=rel_thresh))

    def test_05(self):
        # Multiple Polars Series
        assert rl.log_expit(pl.Series([-1.0, 1.0])).to_list() == [rl.log_expit(-1.0), rl.log_expit(1.0)]

        # Missing Values
        assert rl.log_expit(pl.Series([0.5, None])).to_list()[1] is None
        assert all(x is None for x in rl.log_expit(pl.Series([None, None], dtype=pl.Float64)).to_list())

        # Expressions
        assert (pl.LazyFrame({"x": [-1.0, 1.0]})
            .select(result = expr.special.log_expit(pl.col("x")))
            .collect())["result"].to_list() == [rl.log_expit(-1.0), rl.log_expit(1.0)]
