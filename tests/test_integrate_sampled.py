#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import sys
import math
from fractions import Fraction
import pytest
import mpmath as mp
import numpy as np
from scipy import integrate as sp
from rustylab import integrate as rl

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6
mp.mp.dps = 40

#-----------------------------------------------------------------------------#
# ---- HELPERS
#-----------------------------------------------------------------------------#
rng = np.random.default_rng(20261111)
Y3 = rng.normal(size=(3, 7, 5))
X1 = np.sort(rng.uniform(size=7)) * 3
XF = np.sort(rng.uniform(size=(3, 7, 5)), axis=1) * 3

def approx(expected, rel = rel_thresh, abs_ = abs_thresh):
    return pytest.approx(expected, rel = rel, abs = abs_)

def same(mine, ref, rel = rel_thresh, abs_ = abs_thresh):
    """Equal shapes and values, real or complex."""
    assert np.shape(mine) == np.shape(ref)
    np.testing.assert_allclose(np.asarray(mine), np.asarray(ref), rtol=rel, atol=abs_)

def both(name, *args, **kwargs):
    """The same call on rustylab and on SciPy."""
    return getattr(rl, name)(*args, **kwargs), getattr(sp, name)(*args, **kwargs)

def exact_cumulative(name, y, axis):
    """The rule's per-interval pieces on even spacing (dx = 1), prefix-summed
    in exact rational arithmetic and rounded once per entry."""
    a = np.moveaxis(np.asarray(y, dtype=float), axis, -1)
    out = np.empty(a.shape[:-1] + (a.shape[-1] - 1,))
    for idx in np.ndindex(a.shape[:-1]):
        c = [Fraction(v) for v in a[idx]]
        m = len(c) - 1
        if name == "cumulative_trapezoid":
            pieces = [(c[i] + c[i + 1]) / 2 for i in range(m)]
        else:
            pieces = []
            for i in range(0, m - 1, 2):
                y0, y1, y2 = c[i:i + 3]
                pieces += [(5 * y0 + 8 * y1 - y2) / 12, (-y0 + 8 * y1 + 5 * y2) / 12]
            if m % 2:
                y0, y1, y2 = c[-3:]
                pieces.append((-y0 + 8 * y1 + 5 * y2) / 12)
        s = Fraction(0)
        for k, p in enumerate(pieces):
            s += p
            out[idx + (k,)] = float(s)
    return np.moveaxis(out, -1, axis)

#-----------------------------------------------------------------------------#
# ---- TRAPEZOID(y, x = None, dx = 1.0, axis = -1)
#-----------------------------------------------------------------------------#
class Testtrapezoid:
    def test_01(self):
        # Even spacing, explicit spacing, sample positions
        assert rl.trapezoid([1, 4, 9, 16, 25]) == 42.0
        assert rl.trapezoid([1, 4, 9, 16, 25], dx=0.5) == 21.0
        assert rl.trapezoid([1, 4, 9, 16, 25], x=[0, 1, 3, 4, 7]) == 89.5
        assert isinstance(rl.trapezoid([1, 2, 3]), float)

    def test_02(self):
        # Every axis, shared and full sample positions, against SciPy
        for axis in (0, 1, 2, -1, -2):
            same(*both("trapezoid", Y3, axis=axis))
            same(*both("trapezoid", Y3, dx=0.3, axis=axis))
        same(*both("trapezoid", Y3, x=X1, axis=1))
        same(*both("trapezoid", Y3, x=XF, axis=1))

    def test_03(self):
        # Exact for straight lines; complex samples
        x = np.sort(rng.uniform(size=11))
        assert rl.trapezoid(3 * x - 1, x=x) == approx(1.5 * (x[-1]**2 - x[0]**2) - (x[-1] - x[0]))
        val = rl.trapezoid([1j, 2, 3, 4 + 1j])
        assert isinstance(val, complex) and val == 7 + 1j

    def test_04(self):
        # Fewer than two samples integrate to zero; scalars and bad axes are refused
        assert rl.trapezoid([3.0]) == 0.0
        assert rl.trapezoid([]) == 0.0
        with pytest.raises(ValueError, match="at least one axis"):
            rl.trapezoid(3.0)
        with pytest.raises(ValueError, match="out of bounds"):
            rl.trapezoid([1, 2], axis=1)
        with pytest.raises(ValueError, match="x must have shape"):
            rl.trapezoid([1, 2, 3], x=[0, 1])
        with pytest.raises(TypeError, match="real numbers"):
            rl.trapezoid([1, 2, 3], x=[0, 1j, 2])
        with pytest.raises(TypeError):
            rl.trapezoid(["a", "b"])

    def test_05(self):
        # Large arrays take the parallel path and agree with the serial result
        # The trapezoid rule's own error, h²/12·(f'(b) - f'(a)), is part of the expected value
        h = 3 / 400_000
        y = np.sin(np.linspace(0, 3, 400_001))
        expected = (1 - math.cos(3)) + h * h / 12 * (math.cos(3) - 1)
        assert rl.trapezoid(y, dx=h) == approx(expected)
        big = rng.normal(size=(300, 1001))
        for axis in (0, 1):
            same(*both("trapezoid", big, axis=axis))

    def test_06(self, monkeypatch):
        # Without NumPy: nested lists in, nested lists out
        monkeypatch.setitem(sys.modules, "numpy", None)
        assert rl.trapezoid([[0, 1, 2], [3, 4, 5]], axis=0) == [1.5, 2.5, 3.5]
        assert rl.trapezoid([1, 2, 3]) == 4.0
        with pytest.raises(TypeError):
            rl.trapezoid([[1, 2], [3]])

#-----------------------------------------------------------------------------#
# ---- CUMULATIVE_TRAPEZOID(y, x = None, dx = 1.0, axis = -1, initial = None)
#-----------------------------------------------------------------------------#
class Testcumulative_trapezoid:
    def test_01(self):
        same(rl.cumulative_trapezoid([1, 4, 9, 16, 25]), [2.5, 9, 21.5, 42])
        same(rl.cumulative_trapezoid([1, 4, 9, 16, 25], initial=0), [0, 2.5, 9, 21.5, 42])
        same(*both("cumulative_trapezoid", [1, 4, 9, 16, 25], x=[0, 1, 3, 4, 7]))

    def test_02(self):
        for axis in (0, 1, 2):
            same(*both("cumulative_trapezoid", Y3, axis=axis))
            same(*both("cumulative_trapezoid", Y3, axis=axis, initial=0))
        same(*both("cumulative_trapezoid", Y3, x=X1, axis=1))
        same(*both("cumulative_trapezoid", Y3, x=XF, axis=1, initial=0))
        big = rng.normal(size=(66, 1001))
        for axis in (0, 1):
            same(rl.cumulative_trapezoid(big, axis=axis), exact_cumulative("cumulative_trapezoid", big, axis))

    def test_03(self):
        # Edge sizes, and initial other than None or 0
        assert np.shape(rl.cumulative_trapezoid([3.0])) == (0,)
        same(rl.cumulative_trapezoid([3.0], initial=0), [0.0])
        with pytest.raises(ValueError, match="initial must be None or 0"):
            rl.cumulative_trapezoid([1, 2, 3], initial=1)

#-----------------------------------------------------------------------------#
# ---- SIMPSON(y, x = None, *, dx = 1.0, axis = -1)
#-----------------------------------------------------------------------------#
class Testsimpson:
    def test_01(self):
        # Odd and even numbers of samples, even and uneven spacing
        assert rl.simpson([0, 1, 4, 9, 16]) == approx(64 / 3)
        assert rl.simpson([1, 4, 9, 16]) == approx(21.0)
        assert rl.simpson([1, 4, 9], x=[0, 1, 3]) == approx(15.75)
        assert rl.simpson([1.0, 3.0]) == 2.0
        assert rl.simpson([1.0]) == 0.0

    def test_02(self):
        # Quadratics are exact on any spacing, with any number of samples
        for n in range(3, 12):
            x = np.sort(rng.uniform(size=n)) * 4
            y = 2 * x**2 - 3 * x + 1
            exact = 2 * (x[-1]**3 - x[0]**3) / 3 - 1.5 * (x[-1]**2 - x[0]**2) + (x[-1] - x[0])
            assert rl.simpson(y, x=x) == approx(exact)
        # Cubics are exact on even spacing with an even number of intervals
        x = np.linspace(0, 2, 9)
        assert rl.simpson(x**3, x=x) == approx(4.0)

    def test_03(self):
        # Every axis, every spacing, every length, against SciPy
        for axis in (0, 1, 2):
            same(*both("simpson", Y3, axis=axis))
            same(*both("simpson", Y3, dx=0.3, axis=axis))
        same(*both("simpson", Y3, x=X1, axis=1))
        same(*both("simpson", Y3, x=XF, axis=1))
        for n in range(2, 10):
            y = np.exp(np.linspace(0, 1, n))
            x = np.sort(rng.uniform(size=n)) * 3
            same(*both("simpson", y))
            same(*both("simpson", y, x=x))
        same(*both("simpson", np.array([1j, 2, 3, 4 + 1j])))
        big = rng.normal(size=(300, 1002))
        same(*both("simpson", big, axis=1))

    def test_04(self):
        # dx and axis are keyword only
        with pytest.raises(TypeError):
            rl.simpson([1, 2, 3], None, 1.0)

#-----------------------------------------------------------------------------#
# ---- CUMULATIVE_SIMPSON(y, *, x = None, dx = 1.0, axis = -1, initial = None)
#-----------------------------------------------------------------------------#
class Testcumulative_simpson:
    def test_01(self):
        # Against SciPy, for every length on even and uneven spacing
        for n in range(1, 10):
            y = np.exp(np.linspace(0, 1, n))
            x = np.sort(rng.uniform(size=n)) * 3
            same(*both("cumulative_simpson", y))
            same(*both("cumulative_simpson", y, dx=0.2))
            same(*both("cumulative_simpson", y, x=x))

    def test_02(self):
        # The last entry agrees with simpson
        for n in range(3, 10):
            y = np.cos(np.linspace(0, 2, n))
            x = np.sort(rng.uniform(size=n)) * 2
            assert rl.cumulative_simpson(y, x=x)[-1] == approx(rl.simpson(y, x=x))

    def test_03(self):
        # N-d, with initial as a number or an array with one point along axis
        for axis in (0, 1, 2):
            same(*both("cumulative_simpson", Y3, axis=axis))
        same(*both("cumulative_simpson", Y3, x=X1, axis=1))
        same(*both("cumulative_simpson", Y3, x=XF, axis=1))
        same(*both("cumulative_simpson", Y3, axis=1, initial=2.0))
        init = rng.normal(size=(3, 1, 5))
        same(*both("cumulative_simpson", Y3, axis=1, initial=init))
        same(rl.cumulative_simpson([0, 1, 4], initial=1), [1, 1 + 1 / 3, 1 + 8 / 3])
        with pytest.raises(ValueError, match="initial must be a number or an array"):
            rl.cumulative_simpson(Y3, axis=1, initial=np.ones((3, 2, 5)))
        big = rng.normal(size=(66, 1001))
        for axis in (0, 1):
            same(rl.cumulative_simpson(big, axis=axis), exact_cumulative("cumulative_simpson", big, axis))

    def test_04(self):
        # Complex samples, and a complex initial value
        same(*both("cumulative_simpson", np.array([1j, 2, 3, 4 + 1j])))
        base = sp.cumulative_simpson(np.array([1.0, 2.0, 3.0]))
        same(rl.cumulative_simpson([1.0, 2.0, 3.0], initial=1j), np.concatenate([[0], base]) + 1j)

#-----------------------------------------------------------------------------#
# ---- ROMB(y, dx = 1.0, axis = -1, show = False)
#-----------------------------------------------------------------------------#
class Testromb:
    def test_01(self):
        assert rl.romb([2.0, 4.0]) == 3.0
        assert rl.romb([2.0, 4.0, 3.0]) == 7.0
        y = np.exp(np.linspace(0, 1, 9))
        same(*both("romb", y, dx=0.125))
        same(*both("romb", np.arange(10.0).reshape(2, 5), axis=1))
        a = rng.normal(size=(17, 2, 3))
        for axis in (0, -1, 1):
            b = np.moveaxis(a, 0, axis)
            same(*both("romb", b, axis=axis))

    def test_02(self):
        # Exact for polynomials of degree 2k + 1 with 2^k + 1 samples
        x = np.linspace(0, 1, 9)
        assert rl.romb(x**7, dx=1 / 8) == approx(1 / 8)

    def test_03(self, capsys):
        # The table, and invalid sample counts
        rl.romb([1.0, 2.0, 3.0], show=True)
        out = capsys.readouterr().out.splitlines()
        assert out[0].startswith("Romberg extrapolation table") and len(out) == 3
        for n in (1, 4, 6):
            with pytest.raises(ValueError, match="power of two"):
                rl.romb(np.ones(n))

#-----------------------------------------------------------------------------#
# ---- NEWTON_COTES(rn, equal = 0)
#-----------------------------------------------------------------------------#
def exact_newton_cotes(nodes, symmetric):
    """Weights and error coefficient in 40-digit arithmetic."""
    nodes = [mp.mpf(t) for t in nodes]
    n = len(nodes) - 1
    weights = []
    for i in range(n + 1):
        li = lambda x, i=i: mp.fprod([(x - nodes[j]) / (nodes[i] - nodes[j]) for j in range(n + 1) if j != i])
        weights.append(float(mp.quad(li, [nodes[0], nodes[-1]])))
    p = n + 2 if symmetric else n + 1
    q = (lambda x: x + sum(nodes)) if symmetric else (lambda x: 1)
    omega = lambda x: mp.fprod([x - t for t in nodes]) * q(x)
    return np.array(weights), float(mp.quad(omega, [nodes[0], nodes[-1]]) / mp.factorial(p))

class Testnewton_cotes:
    def test_01(self):
        # The classical rules
        an, B = rl.newton_cotes(1)
        assert list(an) == [0.5, 0.5] and B == -1 / 12
        an, B = rl.newton_cotes(2)
        same(an, [1 / 3, 4 / 3, 1 / 3])
        assert B == approx(-1 / 90)
        an, B = rl.newton_cotes(3)
        same(an, [3 / 8, 9 / 8, 9 / 8, 3 / 8])
        assert B == approx(-3 / 80)

    def test_02(self):
        # Identical to SciPy where it is exact, and to 40-digit values beyond
        for n in range(1, 15):
            (an, B), (ref_an, ref_B) = both("newton_cotes", n)
            same(an, ref_an)
            assert B == approx(ref_B)
        for n in (16, 20, 24):
            an, B = rl.newton_cotes(n)
            ex_an, ex_B = exact_newton_cotes(range(n + 1), n % 2 == 0)
            same(an, ex_an)
            assert B == approx(ex_B)

    def test_03(self):
        # Uneven positions, and equal overriding them
        for rn in ([0, 0.5, 2], [0, 1, 2.5, 3.0, 4.0], [0, 1, 1.5, 3.0]):
            an, B = rl.newton_cotes(np.array(rn))
            ex_an, ex_B = exact_newton_cotes(rn, False)
            same(an, ex_an)
            assert B == approx(ex_B)
            same(an, sp.newton_cotes(np.array(rn))[0])
        same(rl.newton_cotes([0, 1, 3], equal=1)[0], rl.newton_cotes(2)[0])
        same(rl.newton_cotes([0, 1, 2])[0], rl.newton_cotes(2)[0])

    def test_04(self):
        with pytest.raises(ValueError, match="positive integer"):
            rl.newton_cotes(0)
        with pytest.raises(ValueError, match="positive integer"):
            rl.newton_cotes(-1)
        with pytest.raises(ValueError, match="start at 0 and end at N"):
            rl.newton_cotes([0, 1, 3])
        with pytest.raises(ValueError, match="start at 0 and end at N"):
            rl.newton_cotes([0, 2, 4])
