#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import sys
import math
import pickle
import warnings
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
def approx(expected, rel = rel_thresh, abs_ = abs_thresh):
    return pytest.approx(expected, rel = rel, abs = abs_)

def no_warnings():
    """Fail the test on any warning raised inside the block."""
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    warnings.simplefilter("error")
    return ctx

def gauss(x):
    return math.exp(-x * x)

#-----------------------------------------------------------------------------#
# ---- QUAD(func, a, b, args = None, full_output = 0, epsabs = 1.49e-8, epsrel = 1.49e-8, limit = 50, points = None, weight = None, wvar = None, wopts = None, maxp1 = 50, limlst = 50, complex_func = False)
#-----------------------------------------------------------------------------#
class Testquad:
    def test_01(self):
        # Smooth integrands on finite ranges, against closed forms
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert rl.quad(lambda x: x**2, 0, 4)[0] == approx(64 / 3)
            assert rl.quad(math.exp, 0, 1)[0] == approx(math.e - 1)
            assert rl.quad(math.sin, 0, math.pi)[0] == approx(2.0)
            assert rl.quad(lambda x: x**30, 0, 1)[0] == approx(1 / 31)
            assert rl.quad(lambda x: 1 / (1 + x * x), -1, 1)[0] == approx(math.pi / 2)

    def test_02(self):
        # Both rules of the pair are exact up to degree 19, so one panel settles it;
        # the Kronrod rule alone stays exact to degree 31
        y, err, info = rl.quad(lambda x: 3 * x**19 - x**7 + 2, -1, 2, full_output=1)
        assert y == approx(3 * (2**20 - 1) / 20 - (2**8 - 1) / 8 + 6)
        assert info["neval"] == 21 and info["last"] == 1
        y, err = rl.quad(lambda x: 3 * x**31 - x**7 + 2, -1, 2)
        assert y == approx(3 * (2**32 - 1) / 32 - (2**8 - 1) / 8 + 6)

    def test_03(self):
        # End-point singularities, accelerated by the epsilon algorithm
        assert rl.quad(lambda x: 1 / math.sqrt(x), 0, 1)[0] == approx(2.0)
        assert rl.quad(math.log, 0, 1)[0] == approx(-1.0)
        assert rl.quad(lambda x: x**-0.9, 0, 1)[0] == approx(10.0, rel=rel_thresh)
        assert rl.quad(lambda x: math.log(x) / math.sqrt(x), 0, 1)[0] == approx(-4.0)

    def test_04(self):
        # Infinite ranges, each direction
        assert rl.quad(lambda x: math.exp(-x), 0, math.inf)[0] == approx(1.0)
        assert rl.quad(math.exp, -math.inf, 0)[0] == approx(1.0)
        assert rl.quad(gauss, -math.inf, math.inf)[0] == approx(math.sqrt(math.pi))
        assert rl.quad(lambda x: 1 / (1 + x * x), 0, math.inf)[0] == approx(math.pi / 2)
        assert rl.quad(lambda x: 1 / (1 + x * x), -math.inf, math.inf)[0] == approx(math.pi)

    def test_05(self):
        # Reversed and empty ranges
        assert rl.quad(math.exp, 1, 0)[0] == approx(1 - math.e)
        assert rl.quad(lambda x: math.exp(-x), math.inf, 0)[0] == approx(-1.0)
        y, err, info = rl.quad(math.exp, 1, 1, full_output=1)
        assert (y, err, info["neval"], info["last"]) == (0.0, 0.0, 0, 0)
        assert rl.quad(lambda x: 1.0, math.inf, math.inf) == (0.0, 0.0)

    def test_06(self):
        # Every form of args: a tuple is splatted, anything else is one argument
        assert rl.quad(lambda x, a: a * x, 0, 1, args=(3,))[0] == approx(1.5)
        assert rl.quad(lambda x, a: a * x, 0, 1, args=3)[0] == approx(1.5)
        assert rl.quad(lambda x, a: x * len(a), 0, 1, args=[1, 2])[0] == approx(1.0)
        assert rl.quad(lambda x, a, b: a * x + b, 0, 1, args=(2, 1))[0] == approx(2.0)

    def test_07(self):
        # Break points split the range where the integrand has kinks
        y, err, info = rl.quad(lambda x: abs(x - 0.3), 0, 1, points=[0.3], full_output=1)
        assert y == approx(0.29)
        assert info["last"] == 2
        assert list(info["pts"]) == [0.0, 0.3, 1.0]
        assert set(info) == {"neval", "last", "iord", "alist", "blist", "rlist", "elist", "pts", "level", "ndin"}
        # Unsorted, duplicated, at an end or outside: all tolerated
        f = lambda x: abs(x - 0.3) + abs(x - 0.7)
        assert rl.quad(f, 0, 1, points=[0.7, 0.3, 0.3, 0.0, 2.0])[0] == approx(0.58)
        assert rl.quad(lambda x: abs(x - 0.3), 1, 0, points=0.3)[0] == approx(-0.29)

    def test_08(self):
        # Break points cannot reach infinity, and must be fewer than limit
        with pytest.raises(ValueError, match="infinite"):
            rl.quad(gauss, -math.inf, math.inf, points=[0.5])
        with pytest.raises(ValueError, match="must be less than limit"):
            rl.quad(lambda x: x, 0, 1, points=list(np.linspace(0.01, 0.99, 60)))
        assert rl.quad(lambda x: x, 0, 1, points=list(np.linspace(0.01, 0.99, 60)), limit=100)[0] == approx(0.5)

    def test_09(self):
        # full_output: the infodict, padded to limit, with the subintervals in creation order
        y, err, info = rl.quad(lambda x: 1 / math.sqrt(x), 0, 1, full_output=1, limit=20)
        assert set(info) == {"neval", "last", "iord", "alist", "blist", "rlist", "elist"}
        last = info["last"]
        assert len(info["alist"]) == 20 and len(info["iord"]) == 20
        assert info["neval"] == 21 * (2 * last - 1)
        assert sorted(info["iord"][:last]) == list(range(last))
        errors = [info["elist"][i] for i in info["iord"][:last]]
        assert errors == sorted(errors, reverse=True)

    def test_10(self):
        # Same sequence of subintervals and evaluations as SciPy's quad on the plain paths
        cases = [
            (lambda x: x**2, 0, 4, {}),
            (lambda x: 1 / math.sqrt(x), 0, 1, {}),
            (math.log, 0, 1, {}),
            (lambda x: math.exp(-x), 0, math.inf, {}),
            (gauss, -math.inf, math.inf, {}),
            (lambda x: abs(x - 0.3), 0, 1, {"points": [0.3]}),
        ]
        for f, a, b, kw in cases:
            mine = rl.quad(f, a, b, full_output=1, **kw)
            ref = sp.quad(f, a, b, full_output=1, **kw)
            assert mine[0] == approx(ref[0])
            assert (mine[2]["neval"], mine[2]["last"]) == (ref[2]["neval"], ref[2]["last"])

    def test_11(self):
        # 'cos' and 'sin' weights on finite ranges, against closed forms
        w = 10.0
        exact = math.cos(2 * w) / w**2 + 2 * math.sin(2 * w) / w - 1 / w**2   # ∫_0^2 x cos(wx)
        assert rl.quad(lambda x: x, 0, 2, weight="cos", wvar=w)[0] == approx(exact)
        exact = (1 - math.cos(3)) / 3                                           # ∫_0^1 sin(3x)
        assert rl.quad(lambda x: 1.0, 0, 1, weight="sin", wvar=3)[0] == approx(exact)
        # cos is even and sin odd in ω
        assert rl.quad(lambda x: x, 0, 2, weight="cos", wvar=-w)[0] == approx(rl.quad(lambda x: x, 0, 2, weight="cos", wvar=w)[0])
        assert rl.quad(lambda x: 1.0, 0, 1, weight="sin", wvar=-3)[0] == approx(-exact)
        # ω = 0
        assert rl.quad(lambda x: x, 0, 2, weight="cos", wvar=0)[0] == approx(2.0)
        assert rl.quad(lambda x: x, 0, 2, weight="sin", wvar=0)[0] == 0.0

    def test_12(self):
        # High frequencies, against mpmath
        f = lambda x: 1 / (1 + x * x)
        exact = mp.quad(lambda x: mp.sin(500 * x) / (1 + x * x), mp.linspace(0, 20, 2001))
        y, err = rl.quad(f, 0, 20, weight="sin", wvar=500, epsabs=1e-13, epsrel=1e-13)
        assert y == approx(float(exact))
        exact = mp.quad(lambda x: mp.exp(x) * mp.cos(50 * x), [0, 3])
        assert rl.quad(math.exp, 0, 3, weight="cos", wvar=50)[0] == approx(float(exact))

    def test_13(self):
        # The oscillatory infodict, and reusing its moments through wopts
        y, err, info = rl.quad(lambda x: x, 0, 2, weight="cos", wvar=10, full_output=1)
        assert {"nnlog", "momcom", "chebmo"} <= set(info)
        assert np.shape(info["chebmo"]) == (25, 50)
        assert info["momcom"] >= 1
        again = rl.quad(lambda x: x, 0, 2, weight="cos", wvar=10, wopts=(info["momcom"], info["chebmo"]))
        assert again[0] == y
        with pytest.raises(ValueError, match="maxp1"):
            rl.quad(lambda x: x, 0, 2, weight="cos", wvar=10, maxp1=0)

    def test_14(self):
        # Fourier integrals over an infinite range: ∫_0^∞ e^{-x} cos(2x) = 1/5, ∫_0^∞ e^{-x} sin(2x) = 2/5
        assert rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="cos", wvar=2)[0] == approx(0.2)
        assert rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="sin", wvar=2)[0] == approx(0.4)
        assert rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="sin", wvar=-2)[0] == approx(-0.4)
        # (-∞, 0]: ∫ e^x sin(2x) = -2/5
        assert rl.quad(math.exp, -math.inf, 0, weight="sin", wvar=2)[0] == approx(-0.4)
        # Slowly decaying: ∫_0^∞ cos(x)/√x = √(π/2)
        f = lambda x: 1 / math.sqrt(x) if x > 0 else 0.0
        assert rl.quad(f, 0, math.inf, weight="cos", wvar=1, epsabs=1e-12)[0] == approx(math.sqrt(math.pi / 2))
        # ω = 0 reduces to a plain infinite integral, or to zero
        assert rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="cos", wvar=0)[0] == approx(1.0)
        assert rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="sin", wvar=0) == (0.0, 0.0)

    def test_15(self):
        # The Fourier infodict, and running out of cycles
        y, err, info = rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="sin", wvar=2, full_output=1)
        assert set(info) == {"neval", "lst", "rslst", "erlst", "ierlst"}
        assert sum(info["rslst"][:info["lst"]]) == approx(y)
        out = rl.quad(lambda x: 1 / (1 + x), 0, math.inf, weight="cos", wvar=1, limlst=3, full_output=1)
        assert len(out) == 5
        assert "maximum number of cycles" in out[3]
        assert set(out[4]) == {1, 2, 3, 4, 5}
        with pytest.warns(rl.IntegrationWarning, match="cycles"):
            rl.quad(lambda x: 1 / (1 + x), 0, math.inf, weight="cos", wvar=1, limlst=3)

    def test_16(self):
        # Invalid Fourier setups
        with pytest.raises(ValueError, match="-inf to inf"):
            rl.quad(gauss, -math.inf, math.inf, weight="cos", wvar=1)
        with pytest.raises(ValueError, match="epsabs > 0"):
            rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="cos", wvar=2, epsabs=0)
        with pytest.raises(ValueError, match="limlst"):
            rl.quad(lambda x: math.exp(-x), 0, math.inf, weight="sin", wvar=2, limlst=2)
        with pytest.raises(TypeError, match="wvar"):
            rl.quad(lambda x: 1.0, 0, 1, weight="cos")

    def test_17(self):
        # Algebraic-logarithmic weights, against closed forms and mpmath
        assert rl.quad(lambda x: 1.0, 0, 1, weight="alg", wvar=(-0.5, -0.5))[0] == approx(math.pi)
        assert rl.quad(lambda x: 1.0, 0, 1, weight="alg-loga", wvar=(0.5, 0.0))[0] == approx(-4 / 9)
        assert rl.quad(lambda x: 1.0, 0, 1, weight="alg-logb", wvar=(0.0, 0.5))[0] == approx(-4 / 9)
        assert rl.quad(lambda x: 1.0, 0, 1, weight="alg-log", wvar=(0.0, 0.0))[0] == approx(2 - math.pi**2 / 6)
        exact = mp.quad(lambda x: mp.cos(x) * (x + 1)**0.3 * (2 - x)**-0.7, [-1, 2])
        assert rl.quad(math.cos, -1, 2, weight="alg", wvar=(0.3, -0.7))[0] == approx(float(exact))
        exact = mp.quad(lambda x: x * x * x**-0.5 * (3 - x)**1.5 * mp.log(x) * mp.log(3 - x), [0, 3])
        assert rl.quad(lambda x: x * x, 0, 3, weight="alg-log", wvar=(-0.5, 1.5))[0] == approx(float(exact))
        # Reversed limits flip the sign of the integral over [min, max]
        assert rl.quad(lambda x: 1.0, 1, 0, weight="alg", wvar=(1, 0))[0] == approx(-0.5)

    def test_18(self):
        # Invalid algebraic setups
        with pytest.raises(ValueError, match="greater than -1"):
            rl.quad(lambda x: 1.0, 0, 1, weight="alg", wvar=(-1.5, 0))
        with pytest.raises(ValueError, match="greater than -1"):
            rl.quad(lambda x: 1.0, 0, 1, weight="alg", wvar=(-1, 0))
        with pytest.raises(ValueError, match="infinite"):
            rl.quad(lambda x: 1.0, 0, math.inf, weight="alg", wvar=(0, 0))
        with pytest.raises(TypeError, match="pair"):
            rl.quad(lambda x: 1.0, 0, 1, weight="alg", wvar=0.5)

    def test_19(self):
        # Cauchy principal values: ⨍_{-1}^{2} dx/x = log 2
        assert rl.quad(lambda x: 1.0, -1, 2, weight="cauchy", wvar=0.0)[0] == approx(math.log(2))
        assert rl.quad(lambda x: 1.0, 2, -1, weight="cauchy", wvar=0.0)[0] == approx(-math.log(2))
        exact = mp.quad(lambda x: (mp.exp(x) - mp.exp(0.3)) / (x - 0.3), [-1, 0.3, 2]) + mp.exp(0.3) * mp.log(1.7 / 1.3)
        assert rl.quad(math.exp, -1, 2, weight="cauchy", wvar=0.3)[0] == approx(float(exact))
        # A pole outside the range is an ordinary integral
        exact = mp.quad(lambda x: mp.exp(x) / (x - 3), [-1, 2])
        assert rl.quad(math.exp, -1, 2, weight="cauchy", wvar=3.0)[0] == approx(float(exact))
        # A pole at the centre of a subinterval is never cut at
        assert rl.quad(lambda x: x * x, -1, 1, weight="cauchy", wvar=0.0)[0] == approx(0.0)
        with pytest.raises(ValueError, match="integration limit"):
            rl.quad(lambda x: 1.0, -1, 2, weight="cauchy", wvar=2.0)
        with pytest.raises(ValueError, match="infinite"):
            rl.quad(lambda x: 1.0, -1, math.inf, weight="cauchy", wvar=0.0)

    def test_20(self):
        # Unknown weights, and points ignored with a warning when a weight is given
        with pytest.raises(ValueError, match="Unknown weight 'foo'"):
            rl.quad(lambda x: 1.0, 0, 1, weight="foo", wvar=1)
        with pytest.warns(rl.IntegrationWarning, match="points is ignored"):
            y, _ = rl.quad(lambda x: x, 0, 1, points=[0.5], weight="cos", wvar=1)
        assert y == approx(math.cos(1) + math.sin(1) - 1)

    def test_21(self):
        # Complex integrands: each part on its own, with the error as a complex number
        y, err = rl.quad(lambda x: complex(x, x * x), 0, 1, complex_func=True)
        assert isinstance(y, complex) and isinstance(err, complex)
        assert y.real == approx(0.5) and y.imag == approx(1 / 3)
        y, err, parts = rl.quad(lambda x: complex(x, x * x), 0, 1, complex_func=True, full_output=1)
        assert set(parts) == {"real", "imag"}
        assert len(parts["real"]) == 1 and parts["real"][0]["neval"] == 21
        with pytest.warns(rl.IntegrationWarning):
            rl.quad(lambda x: complex(math.sin(1 / x) if x else 0.0, 1.0), 0, 1, complex_func=True, limit=3)

    def test_22(self):
        # Tolerance and limit validation
        with pytest.raises(ValueError, match="limit must be at least 1"):
            rl.quad(math.exp, 0, 1, limit=0)
        with pytest.raises(ValueError, match="epsrel must exceed"):
            rl.quad(math.exp, 0, 1, epsabs=0, epsrel=1e-30)
        with pytest.raises(ValueError, match="epsrel must exceed"):
            rl.quad(math.exp, 0, 1, epsabs=-1, epsrel=-1)
        with pytest.raises(ValueError, match="NaN"):
            rl.quad(math.exp, math.nan, 1)
        assert rl.quad(math.exp, 0, 1, epsabs=0, epsrel=1e-13)[0] == approx(math.e - 1)

    def test_23(self):
        # A failed run warns, or with full_output returns a message instead
        f = lambda x: math.sin(1 / x) if x else 0.0
        with pytest.warns(rl.IntegrationWarning, match=r"maximum number of subdivisions \(5\)"):
            rl.quad(f, 0, 1, limit=5)
        out = rl.quad(f, 0, 1, limit=5, full_output=1)
        assert len(out) == 4 and "maximum number of subdivisions (5)" in out[3]
        with pytest.warns(rl.IntegrationWarning, match="probably divergent"):
            rl.quad(lambda x: x**-1.2, 0, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", rl.IntegrationWarning)
            with pytest.raises(rl.IntegrationWarning):
                rl.quad(f, 0, 1, limit=5)

    def test_24(self):
        # An integrand that returns NaN gives NaN and a warning
        with pytest.warns(rl.IntegrationWarning):
            y, err = rl.quad(lambda x: math.nan, 0, 1)
        assert math.isnan(y)

    def test_25(self):
        # Callback errors are re-raised unchanged, and stop the run at once
        calls = []
        def f(x):
            calls.append(x)
            if len(calls) > 30:
                raise ZeroDivisionError("boom")
            return 1 / math.sqrt(x)
        with pytest.raises(ZeroDivisionError, match="boom"):
            rl.quad(f, 0, 1)
        assert len(calls) == 31
        with pytest.raises(TypeError):
            rl.quad(lambda x: "a", 0, 1)
        with pytest.raises(TypeError):
            rl.quad(lambda x: np.array([x, x]), 0, 1)

    def test_26(self):
        # NumPy scalars, integers, and floats subclasses all count as numbers
        assert rl.quad(lambda x: np.float64(x), 0, 1)[0] == approx(0.5)
        assert rl.quad(lambda x: 1, 0, 1)[0] == approx(1.0)
        assert rl.quad(lambda x: True, 0, 2)[0] == approx(2.0)

    def test_27(self, monkeypatch):
        # Without NumPy, the infodict holds lists
        monkeypatch.setitem(sys.modules, "numpy", None)
        y, err, info = rl.quad(lambda x: x, 0, 1, full_output=1)
        assert y == approx(0.5)
        assert isinstance(info["alist"], list) and isinstance(info["iord"], list)

#-----------------------------------------------------------------------------#
# ---- DBLQUAD / TPLQUAD / NQUAD
#-----------------------------------------------------------------------------#
class Testdblquad:
    def test_01(self):
        # Curved and constant limits, func(y, x)
        assert rl.dblquad(lambda y, x: x * y, 0, 1, 0, lambda x: x)[0] == approx(1 / 8)
        assert rl.dblquad(lambda y, x: x * y, 0, 1, 0, 2)[0] == approx(1.0)
        assert rl.dblquad(lambda y, x: y - x, 0, 1, lambda x: x, 1)[0] == approx(1 / 6)
        assert rl.dblquad(lambda y, x, a: a * x * y, 0, 1, 0, 1, args=(3,))[0] == approx(0.75)

    def test_02(self):
        # Infinite limits
        f = lambda y, x: math.exp(-x * x - y * y)
        assert rl.dblquad(f, -math.inf, math.inf, -math.inf, math.inf)[0] == approx(math.pi)

    def test_03(self):
        # Errors from any callback are re-raised; bad limits are refused
        def g(x):
            raise KeyError("lower")
        with pytest.raises(KeyError, match="lower"):
            rl.dblquad(lambda y, x: 1.0, 0, 1, g, 1)
        with pytest.raises(TypeError, match="gfun"):
            rl.dblquad(lambda y, x: 1.0, 0, 1, "a", 1)

class Testtplquad:
    def test_01(self):
        # qfun and rfun take (x, y); func takes (z, y, x)
        f = lambda z, y, x: x * y * z
        expected = sp.tplquad(f, 0, 1, 0, 1, 0, lambda x, y: x + y)[0]
        assert rl.tplquad(f, 0, 1, 0, 1, 0, lambda x, y: x + y)[0] == approx(expected)
        assert rl.tplquad(lambda z, y, x: 1.0, 0, 1, 0, 2, 0, 3)[0] == approx(6.0)
        assert rl.tplquad(lambda z, y, x: z, 0, 1, 0, 1, 0, lambda x, y: 2 * x)[0] == approx(2 / 3)

class Testnquad:
    def test_01(self):
        # Constant ranges, x_0 innermost
        assert rl.nquad(lambda x, y: x * y, [[0, 1], [0, 2]])[0] == approx(1.0)
        assert rl.nquad(lambda x, y, z: x + y + z, [[0, 1]] * 3)[0] == approx(1.5)
        assert rl.nquad(lambda x: x, [(0, 1)])[0] == approx(0.5)

    def test_02(self):
        # Callable ranges and options receive the outer variables, then args
        seen = []
        def r0(y, a):
            seen.append((y, a))
            return (0, y)
        assert rl.nquad(lambda x, y, a: a * x * y, [r0, [0, 1]], args=(2,))[0] == approx(0.25)
        assert seen and all(a == 2 for _, a in seen)
        f = lambda x, y: abs(x - 0.3) * y
        assert rl.nquad(f, [[0, 1], [0, 1]], opts=[{"points": [0.3]}, {}])[0] == approx(0.145)
        assert rl.nquad(f, [[0, 1], [0, 1]], opts=[lambda y: {"points": [0.3]}, {}])[0] == approx(0.145)
        assert rl.nquad(lambda x, y: x * y, [[0, 1], [0, 1]], opts={"epsabs": 1e-3})[0] == approx(0.25)

    def test_03(self):
        # full_output counts calls to func
        y, err, info = rl.nquad(lambda x, y: x * y, [[0, 1], [0, 2]], full_output=True)
        assert info == {"neval": 441}
        assert rl.nquad(lambda x, y, z: x * y * z, [[0, 1]] * 3, full_output=True)[2] == {"neval": 9261}

    def test_04(self):
        # Invalid ranges and options
        with pytest.raises(ValueError, match="one entry per range"):
            rl.nquad(lambda x, y: x * y, [[0, 1], [0, 1]], opts=[{}])
        with pytest.raises(TypeError, match="Unknown quad option 'foo'"):
            rl.nquad(lambda x, y: x * y, [[0, 1], [0, 1]], opts={"foo": 1})
        with pytest.raises(ValueError, match="at least one range"):
            rl.nquad(lambda: 1.0, [])
        with pytest.raises(TypeError):
            rl.nquad(lambda x, y: x * y, [[0, 1]])

    def test_05(self):
        # A failed inner integration warns
        f = lambda x, y: math.sin(1 / x) if x else 0.0
        with pytest.warns(rl.IntegrationWarning):
            rl.nquad(f, [[0, 1], [0, 1]], opts=[{"limit": 3}, {}])

#-----------------------------------------------------------------------------#
# ---- FIXED_QUAD(func, a, b, args = None, n = 5)
#-----------------------------------------------------------------------------#
class Testfixed_quad:
    def test_01(self):
        # Exact for polynomials of degree 2n - 1, and SciPy's value otherwise
        for n in (1, 2, 5, 10, 30):
            val, none = rl.fixed_quad(lambda x: x**(2 * n - 1) + 1, 0, 1, n=n)
            assert none is None
            assert val == approx(1 / (2 * n) + 1)
        assert rl.fixed_quad(np.cos, 0, 1)[0] == approx(sp.fixed_quad(np.cos, 0, 1)[0])
        assert rl.fixed_quad(np.cos, 0, 1, n=1)[0] == approx(math.cos(0.5))

    def test_02(self):
        # Leading axes are kept; complex values and scalar returns work
        val, _ = rl.fixed_quad(lambda x: np.vstack([x, x**2]), 0, 1)
        assert np.allclose(val, [0.5, 1 / 3], rtol=rel_thresh)
        val, _ = rl.fixed_quad(lambda x: x + 1j * x, 0, 1)
        assert isinstance(val, complex) and val == approx(0.5 + 0.5j)
        assert rl.fixed_quad(lambda x: 2.0, 0, 3)[0] == approx(6.0)
        assert rl.fixed_quad(lambda x, a: a * x, 0, 1, args=(4,))[0] == approx(2.0)

    def test_03(self):
        # Invalid orders, limits and shapes
        with pytest.raises(ValueError, match="positive integer"):
            rl.fixed_quad(np.cos, 0, 1, n=0)
        with pytest.raises(ValueError, match="finite limits"):
            rl.fixed_quad(np.cos, 0, math.inf)
        with pytest.raises(ValueError, match="last axis"):
            rl.fixed_quad(lambda x: x[:2], 0, 1)

    def test_04(self, monkeypatch):
        # Without NumPy the nodes arrive as a list
        monkeypatch.setitem(sys.modules, "numpy", None)
        val, _ = rl.fixed_quad(lambda x: [t * t for t in x], 0, 1, n=3)
        assert val == approx(1 / 3)

#-----------------------------------------------------------------------------#
# ---- LEBEDEV_RULE(n)
#-----------------------------------------------------------------------------#
# The order of every rule, with its number of points
LEBEDEV_SIZES = {3: 6, 5: 14, 7: 26, 9: 38, 11: 50, 13: 74, 15: 86, 17: 110,
                 19: 146, 21: 170, 23: 194, 25: 230, 27: 266, 29: 302,
                 31: 350, 35: 434, 41: 590, 47: 770, 53: 974, 59: 1202,
                 65: 1454, 71: 1730, 77: 2030, 83: 2354, 89: 2702, 95: 3074,
                 101: 3470, 107: 3890, 113: 4334, 119: 4802, 125: 5294,
                 131: 5810}

def sphere_monomial(a, b, c):
    """The integral of x^a y^b z^c over the unit sphere, rounded from 40 digits."""
    if a % 2 or b % 2 or c % 2:
        return 0.0
    half = lambda k: mp.gamma(mp.mpf(k + 1) / 2)
    return float(2 * half(a) * half(b) * half(c) / half(a + b + c + 2))

def sorted_rule(x, w):
    """The points and weights of a rule, by ascending x, then y, then z."""
    order = np.lexsort(np.round(x, 12)[::-1])
    return x[:, order], w[order]

class Testlebedev_rule:
    def test_01(self):
        # SciPy's points and weights, up to order; on the sphere, summing to 4π
        for n, size in LEBEDEV_SIZES.items():
            x, w = rl.lebedev_rule(n)
            xs, ws = sp.lebedev_rule(n)
            assert x.shape == (3, size) and w.shape == (size,)
            assert x.dtype == w.dtype == np.float64
            assert np.allclose(np.linalg.norm(x, axis=0), 1, rtol=rel_thresh, atol=abs_thresh)
            assert w.sum() == approx(4 * math.pi)
            x, w = sorted_rule(x, w)
            xs, ws = sorted_rule(xs, ws)
            assert np.allclose(x, xs, rtol=rel_thresh, atol=abs_thresh)
            assert np.allclose(w, ws, rtol=rel_thresh, atol=abs_thresh)

    def test_02(self):
        # Exact for monomials of degree up to n; with a Legendre polynomial
        # P_k(u·x) about a direction u off the symmetry axes, 1 + P_k
        # integrates to 4π for every 1 <= k <= n, and not for k = n + 1
        u = np.array([[1, 2, 3], [3, -1, 2], [2, 5, -4]], dtype=float)
        u /= np.linalg.norm(u, axis=1)[:, None]
        for n in LEBEDEV_SIZES:
            x, w = rl.lebedev_rule(n)
            d = n - 1
            for a, b, c in ((d, 0, 0), (0, d, 0), (d - 2, 2, 0), (d - 4, 2, 2),
                            (2, 2, d - 4), (n, 0, 0), (n - 2, 1, 1), (1, 1, 1)):
                if min(a, b, c) >= 0:
                    f = x[0]**a * x[1]**b * x[2]**c
                    assert w @ f == approx(sphere_monomial(a, b, c))
            t = u @ x
            legendre = lambda k: np.polynomial.legendre.legval(t, [0] * k + [1])
            for k in range(1, n + 1):
                assert (1 + legendre(k)) @ w == approx(np.full(3, 4 * math.pi))
            assert (1 + legendre(n + 1)) @ w != approx(np.full(3, 4 * math.pi))

    def test_03(self):
        # A smooth integrand converges to its integral, 4π·sinh(1) for exp(z);
        # orders 13, 25 and 27, and only those, have negative weights
        x, w = rl.lebedev_rule(131)
        assert w @ np.exp(x[2]) == approx(4 * math.pi * math.sinh(1))
        negative = {n for n in LEBEDEV_SIZES if rl.lebedev_rule(n)[1].min() < 0}
        assert negative == {13, 25, 27}

    def test_04(self):
        # Orders without a rule raise as SciPy does, with its message
        for n in (-1, 0, 1, 2, 4, 33, 37, 133):
            with pytest.raises(NotImplementedError, match="not available") as ours:
                rl.lebedev_rule(n)
            with pytest.raises(NotImplementedError) as theirs:
                sp.lebedev_rule(n)
            assert str(ours.value) == str(theirs.value)

    def test_05(self, monkeypatch):
        # Without NumPy the rule arrives as lists, with the same values
        x_np, w_np = rl.lebedev_rule(5)
        monkeypatch.setitem(sys.modules, "numpy", None)
        x, w = rl.lebedev_rule(5)
        assert isinstance(x, list) and isinstance(w, list)
        assert all(r == approx(r_np) for r, r_np in zip(x, x_np.tolist()))
        assert w == approx(w_np.tolist())

#-----------------------------------------------------------------------------#
# ---- QUAD_VEC(f, a, b, epsabs = 1e-200, epsrel = 1e-8, norm = '2', cache_size = 1e8, limit = 10000, workers = 1, points = None, quadrature = None, full_output = False, *, args = None)
#-----------------------------------------------------------------------------#
class Testquad_vec:
    def test_01(self):
        # Every component at once, in the shape f returns
        res, err = rl.quad_vec(lambda x: np.array([x, x**2, x**3]), 0, 1)
        assert np.allclose(res, [1 / 2, 1 / 3, 1 / 4], rtol=rel_thresh)
        res, err = rl.quad_vec(lambda x: np.array([[x, 1], [x**2, 2]]), 0, 1)
        assert res.shape == (2, 2) and np.allclose(res, [[0.5, 1], [1 / 3, 2]], rtol=rel_thresh, atol=abs_thresh)
        res, err = rl.quad_vec(lambda x: x**2, 0, 1)
        assert isinstance(res, float) and res == approx(1 / 3)
        res, err = rl.quad_vec(lambda x: [x, x**2], 0, 1)
        assert np.allclose(res, [0.5, 1 / 3], rtol=rel_thresh, atol=abs_thresh)

    def test_02(self):
        # Infinite ranges, reversed ranges, complex values
        assert rl.quad_vec(lambda x: math.exp(-x * x), -math.inf, math.inf)[0] == approx(math.sqrt(math.pi))
        assert rl.quad_vec(lambda x: math.exp(-x), 0, math.inf)[0] == approx(1.0)
        assert rl.quad_vec(lambda x: math.exp(x), -math.inf, 0)[0] == approx(1.0)
        assert rl.quad_vec(lambda x: x, 1, 0)[0] == approx(-0.5)
        res, _ = rl.quad_vec(lambda x: x + 1j * x, 0, 1)
        assert isinstance(res, complex) and res == approx(0.5 + 0.5j)

    def test_03(self):
        # args (keyword only), norms, rules, break points
        res, _ = rl.quad_vec(lambda x, n: x**n, 0, 1, args=(np.arange(4),))
        assert np.allclose(res, [1, 1 / 2, 1 / 3, 1 / 4], rtol=rel_thresh, atol=abs_thresh)
        assert rl.quad_vec(lambda x, a: a * x, 0, 1, args=3)[0] == approx(1.5)
        res, _ = rl.quad_vec(lambda x: np.array([x, 100 * x]), 0, 1, norm="max")
        assert np.allclose(res, [0.5, 50], rtol=rel_thresh, atol=abs_thresh)
        for rule in ("gk15", "gk21"):
            assert rl.quad_vec(np.sin, 0, 1, quadrature=rule)[0] == approx(1 - math.cos(1))
        # The trapezoid rule on each final subinterval [a, b] (16 panels of
        # h = (b - a)/16) is off by exactly h²/12·(f'(b) - f'(a)) plus O(h⁴),
        # so the expected value is the exact integral plus those terms
        res, err, info = rl.quad_vec(np.sin, 0, 1, quadrature="trapezoid", full_output=True)
        a, b = info.intervals[:, 0], info.intervals[:, 1]
        h = (b - a) / 16
        expected = (1 - math.cos(1)) + math.fsum(h**2 / 12 * (np.cos(b) - np.cos(a)))
        assert res == approx(expected)
        # ...and the error estimate covers the true error
        assert abs(res - (1 - math.cos(1))) <= err

    def test_04(self):
        # The result object
        res, err, info = rl.quad_vec(lambda x: np.array([x, x**2]), 0, 1, full_output=True)
        assert isinstance(info, rl.QuadVecResult)
        assert info.success and info.status == 0 and info.neval == 63
        assert info.intervals.shape == (2, 2) and info.integrals.shape == (2, 2) and info.errors.shape == (2,)
        assert np.allclose(info.integrals.sum(axis=0), res, rtol=rel_thresh, atol=abs_thresh)
        assert info.keys() == ["errors", "integrals", "intervals", "message", "neval", "status", "success"]
        assert info["neval"] == 63 and "status" in info and "foo" not in info
        with pytest.raises(KeyError):
            info["foo"]
        assert "neval: 63" in repr(info)

    def test_05(self):
        # Status codes: limit reached, roundoff, non-finite values
        assert rl.quad_vec(lambda x: abs(x - 0.33), 0, 1, limit=3, full_output=True)[2].status == 1
        assert rl.quad_vec(np.sin, 0, 1, epsrel=0, epsabs=0, full_output=True)[2].status == 2
        res, err, info = rl.quad_vec(lambda x: math.nan, 0, 1, full_output=True)
        assert info.status == 3 and not info.success and math.isnan(res)

    def test_06(self):
        # Parallel workers: threads, or any map-like callable (args are bound for it)
        assert rl.quad_vec(lambda x: x, 0, 1, workers=2)[0] == approx(0.5)
        assert rl.quad_vec(lambda x, a: a * x, 0, 1, workers=map, args=(3,))[0] == approx(1.5)
        bound = rl._BoundIntegrand(math.pow, (2,))
        assert bound(3.0) == 9.0
        assert pickle.loads(pickle.dumps(bound))(4.0) == 16.0

    def test_07(self):
        # Invalid input
        with pytest.raises(ValueError, match="Unknown norm"):
            rl.quad_vec(lambda x: x, 0, 1, norm="1")
        with pytest.raises(ValueError, match="Unknown quadrature"):
            rl.quad_vec(lambda x: x, 0, 1, quadrature="gk7")
        with pytest.raises(ValueError, match="finite limits"):
            rl.quad_vec(lambda x: x, 0, math.inf, quadrature="trapezoid")
        with pytest.raises(ValueError, match="one shape"):
            rl.quad_vec(lambda x: np.ones(1 if x < 0.5 else 2), 0, 1)
        with pytest.raises(ValueError, match="workers"):
            rl.quad_vec(lambda x: x, 0, 1, workers=0)
        with pytest.raises(ZeroDivisionError):
            rl.quad_vec(lambda x: 1 / 0, 0, 1)
        for size in (-1, math.nan):
            with pytest.raises(ValueError, match="cache_size"):
                rl.quad_vec(lambda x: x, 0, 1, cache_size=size)

    def test_08(self, monkeypatch):
        # Without NumPy: nested lists in, nested lists out
        monkeypatch.setitem(sys.modules, "numpy", None)
        res, err = rl.quad_vec(lambda x: [[x, 1.0], [x * x, 2.0]], 0, 1)
        assert isinstance(res, list)
        assert np.allclose(res, [[0.5, 1.0], [1 / 3, 2.0]], rtol=rel_thresh, atol=abs_thresh)

    def test_09(self):
        # cache_size bounds the memory of the subintervals' integrals (8 bytes
        # per real component): those past it are dropped, smallest error first,
        # and recomputed only if needed. Dropping changes how the total is
        # summed, so the result may move by rounding; on this integrand the
        # subdivision and the error still match an unbounded cache exactly, and
        # only neval and info.integrals differ
        f = lambda x: np.array([np.sin(100 * x), np.cos(100 * x), np.sqrt(x)])
        one = 3 * 8
        for size, workers in ((0, 1), (2 * one, 1), (5 * one + 1, 1), (0, 2), (2 * one, 2), (math.inf, 1)):
            # Each worker bisects a subinterval per round: compare like with like
            ref, ref_err, ref_info = rl.quad_vec(f, 0, 3, workers=workers, full_output=True)
            assert len(ref_info.errors) > 20 and np.isfinite(ref_info.integrals).all()
            res, err, info = rl.quad_vec(f, 0, 3, cache_size=size, workers=workers, full_output=True)
            assert np.allclose(res, ref, rtol=rel_thresh, atol=abs_thresh)
            assert err == ref_err and np.array_equal(info.intervals, ref_info.intervals)
            kept = np.isfinite(info.integrals).all(axis=1)
            assert kept.sum() * one <= size
            assert np.array_equal(info.integrals[kept], ref_info.integrals[kept])
            assert (info.neval > ref_info.neval) if size == 0 else (info.neval >= ref_info.neval)
        # A scalar integrand, with nothing kept
        res, err, info = rl.quad_vec(lambda x: math.sin(30 * x), 0, 3, cache_size=0, full_output=True)
        assert res == approx((1 - math.cos(90)) / 30) and np.isnan(info.integrals).all()

    def test_10(self):
        # The cache counts bytes exactly: 8 per component of a real integral,
        # 16 of a complex one. Live subintervals only grow in number, so the
        # last count is the most ever held: a cache of exactly that keeps all
        f = lambda x: np.array([np.sin(100 * x), np.cos(100 * x), np.sqrt(x)])
        g = lambda x: np.array([np.exp(100j * x), np.sqrt(x)])
        for fn, one in ((f, 3 * 8), (g, 2 * 16)):
            ref, ref_err, ref_info = rl.quad_vec(fn, 0, 3, full_output=True)
            n = len(ref_info.errors)
            res, err, info = rl.quad_vec(fn, 0, 3, cache_size=n * one, full_output=True)
            assert np.isfinite(info.integrals).all() and info.neval == ref_info.neval
            assert np.array_equal(res, ref) and err == ref_err
            res, err, info = rl.quad_vec(fn, 0, 3, cache_size=n * one - 1, full_output=True)
            assert np.isfinite(info.integrals).all(axis=1).sum() == n - 1
            for size in (7 * one, 8 * one - 1):
                info = rl.quad_vec(fn, 0, 3, cache_size=size, full_output=True)[2]
                assert np.isfinite(info.integrals).all(axis=1).sum() == 7

    def test_11(self):
        # The trapezoid rule's halves take over its nodes as their even ones:
        # a bisection samples the 16 odd nodes while the cache keeps the
        # parent's values, all 33 otherwise. Its dropped integrals are rebuilt
        # from the halves' nodes, at no cost, so neither changes the result
        f = lambda x: np.array([np.sin(100 * x), np.cos(100 * x), np.sqrt(x)])
        ref, ref_err, ref_info = rl.quad_vec(f, 0, 3, quadrature="trapezoid", limit=200, full_output=True)
        n = len(ref_info.errors)
        assert n == 200 and ref_info.neval == 17 + 16 * (n - 1)
        for size, neval in ((math.inf, 17 + 16 * (n - 1)), (0, 17 + 33 * (n - 1)), (5 * 3 * 8, 17 + 33 * (n - 1))):
            res, err, info = rl.quad_vec(f, 0, 3, quadrature="trapezoid", limit=200, cache_size=size, full_output=True)
            assert info.neval == neval
            assert np.array_equal(res, ref) and err == ref_err
            assert np.array_equal(info.intervals, ref_info.intervals)
        # Adjacent subintervals share their ends exactly
        assert np.array_equal(ref_info.intervals[1:, 0], ref_info.intervals[:-1, 1])

    def test_12(self):
        # An integral that is not finite is never dropped. The single starting
        # subinterval is bisected before any check, and its value at gk21's
        # centre node, x = 0.5, is inf: dropped and then recomputed, it would
        # leave inf - inf = nan in the total. The run still stops on it
        # (status 3), with the same result as an unbounded cache
        f = lambda x: np.array([math.inf if x == 0.5 else 1 / (x - 0.5), x])
        one = 2 * 8
        ref, ref_err, ref_info = rl.quad_vec(f, 0, 1, full_output=True)
        assert ref_info.status == 3 and np.isfinite(ref).all()
        for size in (0, one, 2 * one - 1):
            res, err, info = rl.quad_vec(f, 0, 1, cache_size=size, full_output=True)
            assert info.status == 3 and np.isfinite(res).all()
            assert np.allclose(res, ref, rtol=rel_thresh, atol=abs_thresh)
            assert err == ref_err and np.array_equal(info.intervals, ref_info.intervals)

    def test_13(self):
        # A run that stops on rounding error (status 2) puts back the
        # subintervals it could not bisect, with or without their integrals:
        # the subdivision and the error match an unbounded cache, and only
        # neval and info.integrals differ
        f = lambda x: np.array([1 / abs(x - 1 / 3), 1.0])
        one = 2 * 8
        for size, workers in ((0, 1), (3 * one, 1), (0, 2)):
            ref, ref_err, ref_info = rl.quad_vec(f, 0, 1, limit=5000, workers=workers, full_output=True)
            assert ref_info.status == 2
            res, err, info = rl.quad_vec(f, 0, 1, limit=5000, workers=workers, cache_size=size, full_output=True)
            assert info.status == 2
            assert np.allclose(res, ref, rtol=rel_thresh, atol=abs_thresh)
            assert err == ref_err and np.array_equal(info.intervals, ref_info.intervals)
            kept = np.isfinite(info.integrals).all(axis=1)
            assert kept.sum() * one <= size
            assert np.array_equal(info.integrals[kept], ref_info.integrals[kept])
            assert (info.neval > ref_info.neval) if size == 0 else (info.neval >= ref_info.neval)

    def test_14(self):
        # Infinite limits: the values kept are already scaled by |dx/dt|, and
        # a recomputed integral is the dropped one exactly. A real integrand
        # takes 8 bytes a component, a complex one 16
        cases = (
            (lambda x: np.array([math.exp(-x * x), 1 / (1 + x * x)]), -math.inf, math.inf, 2 * 8),
            (lambda x: np.array([math.exp(x), x * math.exp(2 * x)]), -math.inf, 0, 2 * 8),
            (lambda x: np.array([np.exp((-1 + 3j) * x), x * math.exp(-x)]), 0, math.inf, 2 * 16),
        )
        for f, a, b, one in cases:
            ref, ref_err, ref_info = rl.quad_vec(f, a, b, full_output=True)
            assert len(ref_info.errors) > 3 and np.isfinite(ref_info.integrals).all()
            for size in (0, 3 * one, 4 * one - 1):
                res, err, info = rl.quad_vec(f, a, b, cache_size=size, full_output=True)
                assert np.allclose(res, ref, rtol=rel_thresh, atol=abs_thresh)
                assert err == ref_err and np.array_equal(info.intervals, ref_info.intervals)
                kept = np.isfinite(info.integrals).all(axis=1)
                assert kept.sum() * one <= size and not kept.all()
                assert np.array_equal(info.integrals[kept], ref_info.integrals[kept])
                assert (info.neval > ref_info.neval) if size == 0 else (info.neval >= ref_info.neval)

    def test_15(self):
        # A budget that tracks the trapezoid rule's node values without
        # holding them all: the ones dropped are those of the subintervals with
        # the smallest errors, which are bisected last if at all. Half of them
        # here, at 17 * 3 * 8 bytes each, already saves every evaluation the
        # unbounded cache saves; a budget short of one subinterval's node
        # values keeps none and samples all 33 points of each bisection
        f = lambda x: np.array([np.sin(100 * x), np.cos(100 * x), np.sqrt(x)])
        one, nodes = 3 * 8, 17 * 3 * 8
        ref, ref_err, ref_info = rl.quad_vec(f, 0, 3, quadrature="trapezoid", limit=200, full_output=True)
        n = len(ref_info.errors)
        for size, neval in ((n * (one + nodes // 2), 17 + 16 * (n - 1)), (nodes - 1, 17 + 33 * (n - 1))):
            res, err, info = rl.quad_vec(f, 0, 3, quadrature="trapezoid", limit=200, cache_size=size, full_output=True)
            assert info.neval == neval
            assert np.array_equal(res, ref) and err == ref_err
            assert np.array_equal(info.intervals, ref_info.intervals)

    def test_16(self):
        # The trapezoid rule with break points, several workers, and a run
        # that stops on rounding error: neighbouring starting subintervals
        # share their ends, sampled once, and no budget changes the result
        f = lambda x: np.array([np.sin(100 * x), np.cos(100 * x), np.sqrt(x)])
        assert rl.quad_vec(f, 0, 3, quadrature="trapezoid", points=[1.0, 2.0], limit=1, full_output=True)[2].neval == 3 * 17 - 2
        g = lambda x: np.array([1 / abs(x - 1 / 3), 1.0])
        for fn, kw in ((f, {"points": [1.0, 2.0], "limit": 200}), (f, {"workers": 3, "limit": 200}),
                       (f, {"points": [1.0, 2.0], "workers": 4, "limit": 200}), (g, {"limit": 5000})):
            ref, ref_err, ref_info = rl.quad_vec(fn, 0, 3, quadrature="trapezoid", full_output=True, **kw)
            for size in (0, 3000):
                res, err, info = rl.quad_vec(fn, 0, 3, quadrature="trapezoid", cache_size=size, full_output=True, **kw)
                assert info.status == ref_info.status
                assert np.array_equal(res, ref) and err == ref_err
                assert np.array_equal(info.intervals, ref_info.intervals)
                assert (info.neval > ref_info.neval) if size == 0 else (info.neval >= ref_info.neval)
        assert ref_info.status == 2

    def test_17(self):
        # Large integrands are built on the crate pool, small ones on the
        # calling thread, to the same bits. With the 'max' norm, R copies of a
        # 3-component integrand have the same error estimates as the original,
        # so the subdivision is the same, and every component goes through the
        # same operations: the result must be the original's, tiled. R is
        # large enough for every round of the copies to take the pool (2^18
        # node values a round for a Gauss-Kronrod rule, 2^20 for the
        # trapezoid rule), and leaves a last block of components shorter than
        # the others. A budget scaled by R drops the same subintervals' values
        base = lambda x: np.array([np.sin(100 * x), np.cos(100 * x), np.sqrt(x)])
        cbase = lambda x: np.array([np.exp(100j * x), np.sqrt(x) + 0j, 1j * x])
        cases = (
            (base, 0, 3, 3000, {}),
            (base, 0, 3, 3000, {"workers": 2}),
            (base, 0, 3, 3000, {"cache_size": 7 * 3 * 8}),
            (base, 0, 3, 3000, {"cache_size": 0}),
            (base, 0, 3, 11000, {"quadrature": "trapezoid", "limit": 100}),
            (base, 0, 3, 11000, {"quadrature": "trapezoid", "limit": 100, "cache_size": 40 * 3 * 8}),
            (cbase, 0, 3, 3000, {}),
            (lambda x: np.array([math.exp(-x * x), 1 / (1 + x * x), math.exp(-abs(x)) * math.cos(5 * x)]),
             -math.inf, math.inf, 3000, {}),
        )
        for f, a, b, R, kw in cases:
            kw = {"cache_size": 1e8, **kw}
            ref, ref_err, ref_info = rl.quad_vec(f, a, b, norm="max", full_output=True, **kw)
            assert len(ref_info.errors) > 15
            kw["cache_size"] *= R
            tiled = lambda x, f=f: np.tile(f(x), R)
            res, err, info = rl.quad_vec(tiled, a, b, norm="max", full_output=True, **kw)
            assert np.array_equal(res, np.tile(ref, R)) and err == ref_err
            assert info.status == ref_info.status and info.neval == ref_info.neval
            assert np.array_equal(info.intervals, ref_info.intervals)
            assert np.array_equal(info.errors, ref_info.errors)
            assert np.array_equal(info.integrals, np.tile(ref_info.integrals, (1, R)), equal_nan=True)

    def test_18(self):
        # The pool's size never changes the result, whatever the norm: the
        # same integrand, large enough for every rule to take the pool, on 1
        # and on 4 threads, in fresh interpreters
        import os, subprocess
        code = (
            "import pickle, sys, numpy as np\n"
            "from rustylab import integrate as rl\n"
            "k = np.linspace(1, 60, 32000)\n"
            "out = [rl.quad_vec(lambda x: np.sin(k * x) + 1j * np.sqrt(x), 0, 3, norm=n, limit=60, full_output=True,"
            " cache_size=c, quadrature=q) for n in ('2', 'max') for c, q in ((1e8, None), (2e6, None), (1e8, 'trapezoid'))]\n"
            "sys.stdout.buffer.write(pickle.dumps([(r, e, i.intervals, i.integrals, i.neval) for r, e, i in out]))\n"
        )
        runs = []
        for threads in ("1", "4"):
            env = {**os.environ, "RUSTYLAB_MAX_THREADS": threads}
            runs.append(pickle.loads(subprocess.run([sys.executable, "-c", code], env=env, check=True,
                                                    capture_output=True).stdout))
        for (res1, err1, iv1, ig1, n1), (res4, err4, iv4, ig4, n4) in zip(*runs):
            assert err1 == err4 and n1 == n4
            assert np.array_equal(res1, res4) and np.array_equal(iv1, iv4)
            assert np.array_equal(ig1, ig4, equal_nan=True)

#-----------------------------------------------------------------------------#
# ---- TANHSINH(f, a, b, *, args = None, log = False, maxlevel = None, minlevel = 2, atol = None, rtol = None, callback = None)
#-----------------------------------------------------------------------------#
# Points far out on an infinite range overflow `x**2` to `inf`, and a pole on a node
# divides by zero; both are the integrand's own warnings, met on purpose here
@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning",
                            "ignore:divide by zero encountered:RuntimeWarning")
class Testtanhsinh:
    def test_01(self):
        # Smooth, endpoint-singular and infinite-range integrals, against exact values
        cases = [
            (np.exp, 0, 1, math.e - 1),
            (lambda x: 1 / np.sqrt(x), 0, 1, 2.0),
            (lambda x: np.log(x), 0, 1, -1.0),
            (lambda x: np.exp(-x), 0, np.inf, 1.0),
            (lambda x: 1 / (1 + x**2), -np.inf, 0, math.pi / 2),
            (lambda x: np.exp(-x**2), -np.inf, np.inf, math.sqrt(math.pi)),
        ]
        for f, a, b, want in cases:
            res = rl.tanhsinh(f, a, b)
            assert res.success and res.status == 0
            assert res.integral == approx(want)
            assert 0 <= res.error <= 1e-10 * abs(want)

    def test_02(self):
        # Agrees with SciPy, and with mpmath where SciPy is not the reference
        for f, a, b in [(np.cos, 0, 1), (lambda x: np.sin(x) / x, 1, 10)]:
            assert rl.tanhsinh(f, a, b).integral == approx(sp.tanhsinh(f, a, b).integral)
        res = rl.tanhsinh(lambda x: x**-0.5 * np.exp(-x), 0, np.inf)
        assert res.success and res.integral == approx(math.sqrt(math.pi))
        want = float(mp.quad(lambda x: mp.log(x) ** 2 / mp.sqrt(x), [0, 1]))
        assert rl.tanhsinh(lambda x: np.log(x)**2 / np.sqrt(x), 0, 1).integral == approx(want)
        # Next to a limit other than 0 the points cannot get closer than its ulp: the
        # part of a singularity left out shows in the error estimate, not as a false success
        res = rl.tanhsinh(lambda x: 1 / np.sqrt(1 - x), 0, 1)
        assert not res.success and abs(res.integral - 2) <= res.error

    def test_03(self):
        # Reversed and equal limits, and NaN limits
        assert rl.tanhsinh(lambda x: x**2, 1, 0).integral == approx(-1 / 3)
        assert rl.tanhsinh(lambda x: np.exp(-x), np.inf, 0).integral == approx(-1.0)
        res = rl.tanhsinh(np.exp, 2, 2)
        assert (res.integral, res.error, res.nfev, res.status) == (0.0, 0.0, 0, 0)
        res = rl.tanhsinh(np.exp, np.nan, 1)
        assert math.isnan(res.integral) and res.status == -3 and res.nfev == 0

    def test_04(self):
        # Limits and numeric args broadcast; each element stops on its own
        res = rl.tanhsinh(lambda x, c: x**c, 0, [1, 2], args=(np.array([[1], [2], [3]]),))
        assert res.integral.shape == (3, 2) and res.success.all()
        c, b = np.array([[1], [2], [3]]), np.array([1, 2])
        assert np.allclose(res.integral, b**(c + 1) / (c + 1), rtol=rel_thresh, atol=0)
        assert res.nfev.dtype.kind == "i" and res.status.shape == (3, 2)
        # A non-numeric argument is passed as given
        res = rl.tanhsinh(lambda x, s: x if s == "id" else 0 * x, 0, 1, args=("id",))
        assert res.integral == approx(0.5)
        # An element that converges early is not evaluated again
        res = rl.tanhsinh(lambda x, c: x**c, 0, 1, args=([2, -0.75],))
        assert res.success.all() and res.maxlevel[0] > res.maxlevel[1] and res.nfev[0] > res.nfev[1]

    def test_05(self):
        # log=True: logs in and out, negative integrands give complex logs
        res = rl.tanhsinh(lambda x: -x**2 / 2, -np.inf, np.inf, log=True)
        assert res.integral == approx(0.5 * math.log(2 * math.pi))
        assert res.error < math.log(1e-10)
        res = rl.tanhsinh(lambda x: np.log(x + 0j) - 1000, -1, 0, log=True)
        assert res.integral.real == approx(math.log(0.5) - 1000) and res.integral.imag == approx(math.pi)
        res = rl.tanhsinh(lambda x: x, 1, 0, log=True)
        assert np.exp(res.integral) == approx(-(math.e - 1))

    def test_06(self):
        # Complex integrands, levels, tolerances and counts
        res = rl.tanhsinh(lambda x: np.exp(1j * x), 0, math.pi)
        assert isinstance(res.integral, complex) and res.integral == approx(2j)
        res = rl.tanhsinh(np.exp, 0, 1, maxlevel=1)
        assert res.status == -2 and not res.success and math.isnan(res.error) and res.maxlevel == 1
        assert res.nfev <= 12 * 2**1 + 1
        loose, tight = rl.tanhsinh(np.cos, 0, 1, rtol=1e-4), rl.tanhsinh(np.cos, 0, 1, rtol=0, atol=1e-14)
        assert loose.nfev < tight.nfev and loose.success and tight.success
        # minlevel changes how many calls are made, not the result
        calls = []
        def f(x):
            calls.append(len(x))
            return np.cos(x)
        a = rl.tanhsinh(f, 0, 1, minlevel=0, maxlevel=5, rtol=0)
        b = rl.tanhsinh(f, 0, 1, minlevel=4, maxlevel=5, rtol=0)
        assert a.integral == b.integral and a.nfev == b.nfev and a.status == b.status == -2
        assert len(calls) == 8 and calls[6] == sum(calls[:5]) and calls[7] == calls[5]

    def test_07(self):
        # A non-finite value inside the range ends that element only
        res = rl.tanhsinh(lambda x: 1 / (x - 0.5), 0, [1, 0.25])
        assert list(res.status) == [-3, 0] and math.isnan(res.integral[0])
        assert res.integral[1] == approx(math.log(0.25 / 0.5))

    def test_08(self):
        # The callback sees the running state, and StopIteration ends the run
        seen = []
        def cb(res):
            seen.append((res.status, res.maxlevel))
            raise StopIteration
        res = rl.tanhsinh(lambda x: np.sqrt(x), 0, 1, callback=cb)
        assert seen == [(1, 2)] and res.status == -4 and res.maxlevel == 2
        # Once per call to f, the last one seeing the final status
        seen = []
        res = rl.tanhsinh(lambda x: np.sqrt(x), 0, 1, callback=lambda r: seen.append(r.status))
        assert res.success and seen == [1] * (res.maxlevel - 2) + [0]
        with pytest.raises(ZeroDivisionError):
            rl.tanhsinh(np.cos, 0, 1, callback=lambda r: 1 / 0)

    def test_09(self):
        # The result is a read-only mapping
        res = rl.tanhsinh(np.cos, 0, 1)
        assert res.keys() == ["error", "integral", "maxlevel", "nfev", "status", "success"]
        assert res["integral"] == res.integral and "nfev" in res and "x" not in res
        assert "integral: " in repr(res)
        with pytest.raises(KeyError):
            res["x"]
        with pytest.raises(AttributeError):
            res.integral = 1

    def test_10(self):
        # Invalid arguments, errors from f, and shapes f gets wrong
        for kw, msg in [({"maxlevel": -1}, "maxlevel"), ({"maxlevel": 25}, "maxlevel"),
                        ({"minlevel": -1}, "minlevel"), ({"atol": -1}, "atol"),
                        ({"rtol": np.nan}, "rtol"), ({"log": True, "atol": np.inf}, "atol")]:
            with pytest.raises(ValueError, match=msg):
                rl.tanhsinh(np.cos, 0, 1, **kw)
        with pytest.raises(TypeError, match="callable"):
            rl.tanhsinh(3, 0, 1)
        with pytest.raises(TypeError, match="real numbers"):
            rl.tanhsinh(np.cos, 0j, 1)
        with pytest.raises(ValueError, match="broadcast"):
            rl.tanhsinh(np.cos, [0, 0], [1, 1, 1])
        with pytest.raises(ValueError, match="elementwise"):
            rl.tanhsinh(lambda x: x[:2], 0, 1)
        with pytest.raises(ZeroDivisionError):
            rl.tanhsinh(lambda x: 1 / 0, 0, 1)

    def test_11(self, monkeypatch):
        # Without NumPy the points arrive as a list and the result is plain numbers
        monkeypatch.setitem(sys.modules, "numpy", None)
        res = rl.tanhsinh(lambda x: [t * t for t in x], 0, 1)
        assert res.integral == approx(1 / 3) and res.success is True and isinstance(res.nfev, int)
        with pytest.raises(TypeError, match="Without NumPy"):
            rl.tanhsinh(lambda x: x, [0], 1)

    def test_12(self):
        # Enough integrals to be placed and summed on the crate pool: each is still
        # summed in order on one thread, so the result is the one a lone call gives
        rng = np.random.default_rng(0)
        c, b = rng.uniform(-0.5, 3, 1000), rng.uniform(0.5, 4, 1000)
        res = rl.tanhsinh(lambda x, c: x**c, 0, b, args=(c,))
        for i in range(0, 1000, 97):
            one = rl.tanhsinh(lambda x: x**c[i], 0, b[i])
            assert res.integral[i] == one.integral and res.nfev[i] == one.nfev
        # A level large enough to be built on the pool
        res = rl.tanhsinh(np.cos, 0, 1, maxlevel=12, rtol=0)
        assert res.status == -2 and res.maxlevel == 12 and res.integral == math.sin(1)

#-----------------------------------------------------------------------------#
# ---- NSUM(f, a, b, *, step = None, args = None, log = False, maxterms = None, tolerances = None)
#-----------------------------------------------------------------------------#
# The integral of a tail places points far out on an infinite range, where `k**2`
# overflows to `inf`; that is the summand's own warning, met on purpose here
@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning",
                            "ignore:divide by zero encountered:RuntimeWarning")
class Testnsum:
    def test_01(self):
        # Infinite sums, against exact values and mpmath, within the error reported
        cases = [
            (lambda k: 1 / k**2, 1, 1, math.pi**2 / 6),
            (lambda k: 1 / k**3, 1, 1, float(mp.zeta(3))),
            (lambda k: k**-1.1, 1, 1, float(mp.zeta(1.1))),
            (lambda k: 1 / (k**2 + 1), 0, 1, float(mp.nsum(lambda k: 1 / (k**2 + 1), [0, mp.inf]))),
            (lambda x: np.exp(-x), 0, 0.5, 1 / (1 - math.exp(-0.5))),
            (lambda k: 1 / k**2, 1e6, 1, float(mp.zeta(2, 10**6))),
        ]
        for f, a, step, want in cases:
            res = rl.nsum(f, a, np.inf, step=step)
            assert res.success and res.status == 0
            assert abs(res.sum - want) <= res.error <= 1.5e-8 * abs(want)

    def test_02(self):
        # Agrees with SciPy, and tighter tolerances cost more terms and give more digits
        for f in [lambda k: 1 / k**2, lambda k: np.exp(-k / 10) / k]:
            want = sp.nsum(f, 1, np.inf).sum
            assert rl.nsum(f, 1, np.inf).sum == approx(want, rel = 1e-8)
        loose = rl.nsum(lambda k: 1 / k**2, 1, np.inf)
        tight = rl.nsum(lambda k: 1 / k**2, 1, np.inf, tolerances={"rtol": 1e-14})
        assert tight.success and tight.nfev > loose.nfev
        assert tight.sum == approx(math.pi**2 / 6, rel = 1e-14) and tight.error <= 1e-14 * tight.sum
        res = rl.nsum(lambda k: 1 / k**2, 1, np.inf, tolerances={"atol": 1e-4, "rtol": 0})
        assert res.success and res.nfev < loose.nfev and abs(res.sum - math.pi**2 / 6) <= 1e-4

    def test_03(self):
        # Short finite sums are added term by term; long ones take their tail from the integral
        res = rl.nsum(lambda k: k, 1, 10)
        assert (res.sum, res.nfev, res.status) == (55.0, 10, 0) and res.error < 1e-13
        res = rl.nsum(lambda x: x, 0, 1, step=0.1)
        assert res.sum == approx(5.5) and res.nfev == 11
        res = rl.nsum(lambda k: (0.5j)**k, 0, 50)
        assert isinstance(res.sum, complex) and res.sum == approx((1 - 0.5j**51) / (1 - 0.5j))
        res = rl.nsum(lambda k: (-1.0)**k / (k + 1), 0, 999)
        assert res.sum == approx(float(mp.nsum(lambda k: (-1)**k / (k + 1), [0, 999])))
        want = float(mp.zeta(2) - mp.zeta(2, 10**7 + 1))
        res = rl.nsum(lambda k: 1 / k**2, 1, 1e7)
        assert res.success and res.nfev < 10**4 and abs(res.sum - want) <= res.error
        # Negative terms work as well as positive ones
        res = rl.nsum(lambda k: -1 / k**2, 1, np.inf)
        assert res.success and res.sum == approx(-math.pi**2 / 6, rel = 1e-8)

    def test_04(self):
        # Too few terms for the tolerance, and a divergent sum
        res = rl.nsum(lambda k: 1 / k**2, 1, 1000, maxterms=10)
        assert res.status == -4 and not res.success
        assert abs(res.sum - float(mp.zeta(2) - mp.zeta(2, 1001))) <= res.error
        res = rl.nsum(lambda k: 1 / k, 1, np.inf)
        assert res.status == -2 and not res.success

    def test_05(self):
        # Inputs broadcast; invalid ones end only their own element
        res = rl.nsum(lambda k, p: 1 / k**p, 1, np.inf, args=(np.array([[2], [4]]),), step=[1, 2])
        assert res.sum.shape == (2, 2) and res.success.all() and res.nfev.dtype.kind == "i"
        # Step 2 from 1 sums the odd terms: (1 - 2^-p)·ζ(p)
        assert res.sum[:, 0] == approx([float(mp.zeta(2)), float(mp.zeta(4))], rel = 1e-8)
        odd = [float(mp.zeta(q) * (1 - 2.0**-q)) for q in (2, 4)]
        assert res.sum[:, 1] == approx(odd, rel = 1e-8)
        res = rl.nsum(lambda k: 1 / k**2, [1, np.inf, 1, 1, np.nan, 1], [np.inf, np.inf, 0, 5, 5, 5],
                      step=[1, 1, 1, 0, 1, -1])
        assert list(res.status) == [0, -1, -1, -1, -1, -1] and list(res.nfev[1:]) == [0] * 5
        assert np.isnan(res.sum[1:]).all() and np.isnan(res.error[1:]).all()
        # A non-numeric argument is passed as given
        res = rl.nsum(lambda k, s: k if s == "id" else 0 * k, 1, 4, args=("id",))
        assert res.sum == 10.0

    def test_06(self):
        # log=True: logs in and out, beyond the range of floats
        want = -1000 - math.log1p(-math.exp(-1))
        res = rl.nsum(lambda k: -k - 1000, 0, np.inf, log=True)
        # In logs, an error e on a sum S moves log S by about e/S
        assert res.success and abs(res.sum - want) <= math.exp(res.error - res.sum)
        assert res.error < res.sum + math.log(1e-8)
        res = rl.nsum(lambda k: -2 * np.log(k), 1, np.inf, log=True)
        assert np.exp(res.sum) == approx(math.pi**2 / 6, rel = 1e-8)
        # Terms -k, whose logs are complex: the log of the sum is too
        res = rl.nsum(lambda k: np.log(k + 0j) + np.log(-1 + 0j), 1, 4, log=True)
        assert res.sum.real == approx(math.log(10)) and res.sum.imag == approx(math.pi)

    def test_07(self):
        # A non-finite term ends that element only, whether added or integrated
        res = rl.nsum(lambda k: 1 / (k - 5), 1, [10, 4])
        assert list(res.status) == [-3, 0] and math.isnan(res.sum[0])
        assert res.sum[1] == approx(-1 - 1 / 2 - 1 / 3 - 1 / 4)
        res = rl.nsum(lambda k: np.where(k > 1e3, np.nan, 1 / k**2), 1, np.inf)
        assert res.status == -3 and math.isnan(res.sum)

    def test_08(self):
        # The result is a read-only mapping
        res = rl.nsum(lambda k: 1 / k**2, 1, np.inf)
        assert res.keys() == ["error", "nfev", "status", "success", "sum"]
        assert res["sum"] == res.sum and "nfev" in res and "x" not in res
        assert "sum: " in repr(res)
        with pytest.raises(KeyError):
            res["x"]
        with pytest.raises(AttributeError):
            res.sum = 1

    def test_09(self):
        # Invalid arguments, errors from f, and shapes f gets wrong
        f = lambda k: 1 / k**2
        for kw, err, msg in [({"maxterms": 2}, ValueError, "maxterms"),
                             ({"maxterms": 2**24 + 1}, ValueError, "maxterms"),
                             ({"tolerances": {"atol": -1}}, ValueError, "atol"),
                             ({"tolerances": {"rtol": np.nan}}, ValueError, "rtol"),
                             ({"tolerances": {"xtol": 1}}, ValueError, "tolerances"),
                             ({"tolerances": [1e-8]}, TypeError, "tolerances"),
                             ({"log": True, "tolerances": {"atol": np.inf}}, ValueError, "atol")]:
            with pytest.raises(err, match=msg):
                rl.nsum(f, 1, np.inf, **kw)
        with pytest.raises(TypeError, match="callable"):
            rl.nsum(3, 1, np.inf)
        with pytest.raises(TypeError, match="real numbers"):
            rl.nsum(f, 1j, np.inf)
        with pytest.raises(ValueError, match="broadcast"):
            rl.nsum(f, [1, 1], [5, 5, 5])
        with pytest.raises(ValueError, match="elementwise"):
            rl.nsum(lambda k: k[:2], 1, 5)
        with pytest.raises(ZeroDivisionError):
            rl.nsum(lambda k: 1 / 0, 1, np.inf)

    def test_10(self, monkeypatch):
        # Without NumPy the points arrive as a list and the result is plain numbers
        monkeypatch.setitem(sys.modules, "numpy", None)
        res = rl.nsum(lambda x: [1 / (t * t) for t in x], 1, math.inf)
        assert res.sum == approx(math.pi**2 / 6, rel = 1e-8) and res.success is True
        assert isinstance(res.nfev, int)
        with pytest.raises(TypeError, match="Without NumPy"):
            rl.nsum(lambda x: x, [1], 5)

    def test_11(self):
        # Tails far from 0, or slow to decay: the error reported bounds the actual one
        cases = [
            (lambda k: k**-1.1, 1, {"rtol": 1e-12}, float(mp.zeta(1.1))),
            (lambda k: np.exp(-np.sqrt(k)), 0, {"rtol": 1e-14},
             float(mp.nsum(lambda k: mp.e**(-mp.sqrt(k)), [0, mp.inf]))),
            (lambda k: k**-1.5 * np.exp(-k / 1e3), 1, None, float(mp.polylog(1.5, mp.e**(-mp.mpf(1) / 1000)))),
        ]
        for f, a, tol, want in cases:
            res = rl.nsum(f, a, np.inf, tolerances=tol)
            assert res.success and abs(res.sum - want) <= res.error

#-----------------------------------------------------------------------------#
# ---- CUBATURE(f, a, b, *, rule = 'gk21', rtol = 1e-8, atol = 0, max_subdivisions = 10000, args = (), workers = 1, points = None)
#-----------------------------------------------------------------------------#
def monomial_box(e, lo, hi):
    """The exact integral of prod(x_i**e_i) over the box [lo, hi]."""
    return math.prod((h**(k + 1) - l**(k + 1)) / (k + 1) for k, l, h in zip(e, lo, hi))

class Testcubature:
    def test_01(self):
        # Smooth integrals in one to three dimensions, with every rule, against exact values
        cases = [
            (lambda x: np.cos(x[:, 0]), [0], [1], math.sin(1), ("gk21", "gk15")),
            (lambda x: np.exp(x.sum(axis=1)), [0, 0], [1, 1], (math.e - 1)**2, ("gk21", "gk15", "genz-malik")),
            (lambda x: np.sin(x[:, 0]) * np.cos(x[:, 1]), [0, 0], [math.pi, math.pi / 2], 2.0, ("gk21", "genz-malik")),
            (lambda x: np.exp(-x[:, 0]) * x[:, 1] * x[:, 2]**2, [0, 0, 0], [1, 1, 1],
             -math.expm1(-1) / 6, ("gk21", "genz-malik")),
        ]
        for f, a, b, want, rules in cases:
            for rule in rules:
                res = rl.cubature(f, a, b, rule=rule)
                assert res.success and res.status == "converged"
                assert res.estimate == approx(want, rel = 1e-9)
                assert 0 <= res.error <= 1e-8 * abs(want)

    def test_02(self):
        # Agrees with SciPy
        cases = [
            (lambda x: np.exp(-(x**2).sum(axis=-1)), [-1, -2], [2, 1]),
            (lambda x: np.cos(x).prod(axis=-1), [0, 0, 0], [1, 2, 0.5]),
            (lambda x: 1 / (1 + (x**2).sum(axis=-1)), [-1, -1], [1, 2]),
        ]
        for f, a, b in cases:
            for rule in ("gk21", "genz-malik"):
                want = sp.cubature(f, a, b, rule=rule).estimate
                assert rl.cubature(f, a, b, rule=rule).estimate == approx(want, rel = 1e-9)
        # A singular derivative on the boundary, against its exact value
        res = rl.cubature(lambda x: np.sqrt(x.prod(axis=-1)), [0, 0, 0], [1, 2, 3], rule="genz-malik")
        assert res.success and res.estimate == approx(8 / 27 * math.sqrt(216), rel = 1e-8)

    def test_03(self):
        # One region of Genz-Malik is exact for degree 7, its embedded rule for degree 5
        for n in (2, 3, 4):
            lo, hi = [-0.3, 0.2, 1.0, -2.0][:n], [0.9, 1.7, 1.5, -1.0][:n]
            for e in np.ndindex(*(8,) * n):
                if sum(e) > 7:
                    continue
                want = monomial_box(e, lo, hi)
                res = rl.cubature(lambda x: np.prod(x**np.array(e), axis=1), lo, hi, rule="genz-malik", max_subdivisions=0)
                assert res.estimate == approx(want, rel = 1e-13, abs_ = 1e-14)
                if sum(e) <= 5:
                    assert res.error <= 1e-14 * max(1, abs(want))
        res = rl.cubature(lambda x: x[:, 0]**8, [0, 0], [1, 1], rule="genz-malik", max_subdivisions=0)
        assert res.estimate != approx(1 / 9) and res.status == "not_converged" and res.subdivisions == 0
        # A product Gauss-Kronrod rule is exact for degree 31 on each axis
        res = rl.cubature(lambda x: x[:, 0]**31 * x[:, 1]**20, [0, 0], [1, 1], max_subdivisions=0)
        assert res.estimate == approx(1 / (32 * 21))

    def test_04(self):
        # Infinite limits, on one axis or on all
        cases = [
            (lambda x: np.exp(-(x**2).sum(axis=1)), [-np.inf, -np.inf], [np.inf, np.inf], math.pi),
            (lambda x: np.exp(-x.sum(axis=1)), [0, 0], [np.inf, np.inf], 1.0),
            (lambda x: np.exp(x[:, 0]) * x[:, 1], [-np.inf, 0], [0, 1], 0.5),
            (lambda x: 1 / (1 + x[:, 0]**2) / (1 + x[:, 1]**2), [-np.inf, 1], [np.inf, np.inf], math.pi**2 / 4),
        ]
        for f, a, b, want in cases:
            for rule in ("gk21", "genz-malik"):
                res = rl.cubature(f, a, b, rule=rule)
                assert res.success and res.estimate == approx(want, rel = 1e-8)

    def test_05(self):
        # Reversed limits change the sign once per axis; equal limits give zero
        f = lambda x: np.exp(x.sum(axis=1))
        want = (math.e - 1)**2
        assert rl.cubature(f, [1, 0], [0, 1]).estimate == approx(-want)
        assert rl.cubature(f, [1, 1], [0, 0]).estimate == approx(want)
        assert rl.cubature(lambda x: np.exp(-x.sum(axis=1)), [np.inf, 0], [0, np.inf]).estimate == approx(-1.0)
        res = rl.cubature(f, [0, 2], [1, 2])
        assert (res.estimate, res.error, res.status) == (0.0, 0.0, "converged")
        # The regions keep their corners in increasing order, and their own signs
        r = rl.cubature(f, [1, 0], [0, 1]).regions
        assert all((reg.a < reg.b).all() for reg in r)
        assert math.fsum(reg.estimate for reg in r) == approx(-want)

    def test_06(self):
        # Array-valued and complex integrands: every component on the same regions
        c = np.arange(6).reshape(2, 3)
        res = rl.cubature(lambda x: (x[:, 0] * x[:, 1])[:, None, None]**c, [0, 0], [1, 1])
        assert res.success and res.estimate.shape == res.error.shape == (2, 3)
        assert np.allclose(res.estimate, 1 / (c + 1)**2, rtol=rel_thresh, atol=0)
        res = rl.cubature(lambda x: np.exp(1j * x.sum(axis=1)), [0, 0], [math.pi, math.pi])
        assert isinstance(res.estimate, complex) and res.estimate == approx(-4.0)
        # The tolerance holds for every component, the small ones included
        res = rl.cubature(lambda x: np.stack([1e6 * np.exp(x[:, 0]), 1e-6 * np.cos(x[:, 0])], axis=-1), [0], [3])
        assert res.success and (res.error <= 1e-8 * np.abs(res.estimate)).all()

    def test_07(self):
        # args are passed on; points cut the domain, so f never meets them
        res = rl.cubature(lambda x, p, s: s * x.prod(axis=1)**p, [0, 0], [1, 1], args=(2, 3.0))
        assert res.estimate == approx(1 / 3)
        seen = []
        def f(x):
            seen.append(x.copy())
            return (np.abs(x[:, 0] - 0.3) * np.abs(x[:, 1] - 0.6))**-0.25
        want = (4 / 3)**2 * (0.3**0.75 + 0.7**0.75) * (0.6**0.75 + 0.4**0.75)
        res = rl.cubature(f, [0, 0], [1, 1], points=[[0.3, 0.6]], rule="genz-malik")
        x = np.concatenate(seen)
        assert not (x[:, 0] == 0.3).any() and not (x[:, 1] == 0.6).any()
        assert res.success and res.estimate == approx(want, rel = 1e-8) and res.nfev == len(x)
        r = rl.cubature(lambda x: np.ones(len(x)), [0, 0], [1, 1], points=[[0.3, 0.6], [2, 2]], max_subdivisions=0)
        assert len(r.regions) == 4 and r.estimate == approx(1.0)
        # A kink on a cut converges far sooner than one inside a region
        kink = lambda x: np.abs(x[:, 0] - 1 / 3) * np.abs(x[:, 1] - 1 / 3)
        cut = rl.cubature(kink, [0, 0], [1, 1], points=[[1 / 3, 1 / 3]])
        whole = rl.cubature(kink, [0, 0], [1, 1])
        assert cut.success and cut.subdivisions < whole.subdivisions
        assert cut.estimate == approx((5 / 18)**2)

    def test_08(self):
        # workers: a thread pool or a map-like callable, one call per region
        f = lambda x: np.exp(-(x**2).sum(axis=1))
        serial = rl.cubature(f, [0, 0], [2, 3])
        for w in (2, -1, map):
            res = rl.cubature(f, [0, 0], [2, 3], workers=w)
            assert res.success and res.estimate == approx(serial.estimate, rel = 1e-9)
        calls = []
        def mapper(func, chunks):
            calls.append([c.shape for c in chunks])
            return list(map(func, chunks))
        res = rl.cubature(lambda x, s: s * x.sum(axis=1), [0, 0], [1, 1], args=(2.0,), workers=mapper)
        assert res.estimate == approx(2.0) and calls[0] == [(441, 2)]

    def test_09(self):
        # Stops short: max_subdivisions, a region too narrow to split, non-finite values
        res = rl.cubature(lambda x: np.abs(x[:, 0] - 1 / 3), [0, 0], [1, 1], max_subdivisions=3, rtol=0)
        assert res.status == "not_converged" and not res.success and res.subdivisions == 3
        res = rl.cubature(lambda x: 1 / np.abs(x[:, 0] - 1 / 3), [0], [1])
        assert res.status == "not_converged" and res.subdivisions < 200
        res = rl.cubature(lambda x: np.where(x[:, 0] > 0.9, np.inf, 1.0), [0, 0], [1, 1])
        assert res.status == "not_converged" and res.subdivisions == 0 and math.isinf(res.estimate)

    def test_10(self):
        # The result and its regions are read-only mappings
        res = rl.cubature(lambda x: x.sum(axis=1), [0, 0], [1, 1], rtol=1e-6, atol=1e-9)
        assert res.keys() == ["atol", "error", "estimate", "nfev", "regions", "rtol", "status", "subdivisions", "success"]
        assert (res.atol, res.rtol) == (1e-9, 1e-6) and res["estimate"] == res.estimate and "nfev" in res
        assert "regions: [1 CubatureRegion]" in repr(res)
        reg = res.regions[0]
        assert reg.keys() == ["a", "b", "error", "estimate"] and "a" in reg and "x" not in reg
        assert list(reg.a) == [0, 0] and list(reg.b) == [1, 1] and reg["estimate"] == res.estimate
        assert repr(reg).startswith("CubatureRegion(a=array([0., 0.]), b=array([1., 1.])")
        for obj in (res, reg):
            with pytest.raises(KeyError):
                obj["x"]
            with pytest.raises(AttributeError):
                obj.estimate = 1
        # Regions tile the domain, and their sums are the result's
        res = rl.cubature(lambda x: np.exp(-x.sum(axis=1)), [0, 0], [3, 2])
        assert sum(np.prod(r.b - r.a) for r in res.regions) == approx(6.0)
        assert math.fsum(r.estimate for r in res.regions) == approx(res.estimate)
        assert math.fsum(r.error for r in res.regions) == approx(res.error)

    def test_11(self):
        # Invalid arguments, errors from f, and shapes f gets wrong
        f = lambda x: x.sum(axis=1)
        for kw, err, msg in [
            ({"rule": "simpson"}, ValueError, "Unknown rule"),
            ({"rtol": -1}, ValueError, "rtol"), ({"atol": np.nan}, ValueError, "atol"),
            ({"max_subdivisions": -1}, ValueError, "max_subdivisions"),
            ({"workers": 0}, ValueError, "workers"), ({"workers": "x"}, TypeError, "workers"),
            ({"points": [[0.5]]}, TypeError, "points"),
        ]:
            with pytest.raises(err, match=msg):
                rl.cubature(f, [0, 0], [1, 1], **kw)
        with pytest.raises(ValueError, match="two dimensions"):
            rl.cubature(f, [0], [1], rule="genz-malik")
        with pytest.raises(ValueError, match="points per region"):
            rl.cubature(f, [0] * 6, [1] * 6)
        with pytest.raises(ValueError, match="one limit per dimension"):
            rl.cubature(f, [0, 0], [1, 1, 1])
        with pytest.raises(ValueError, match="NaN"):
            rl.cubature(f, [0, np.nan], [1, 1])
        with pytest.raises(TypeError, match="real number"):
            rl.cubature(f, [0j, 0], [1, 1])
        with pytest.raises(TypeError, match="callable"):
            rl.cubature(3, [0], [1])
        with pytest.raises(ValueError, match="one value per point"):
            rl.cubature(lambda x: x.sum(), [0, 0], [1, 1])
        with pytest.raises(ValueError, match="one shape"):
            rl.cubature(lambda x: np.repeat(np.abs(x[:, :1] - 1 / 3), 1 + (len(x) > 441), axis=1), [0, 0], [1, 1])
        with pytest.raises(ZeroDivisionError):
            rl.cubature(lambda x: 1 / 0, [0, 0], [1, 1])

    def test_12(self, monkeypatch):
        # Without NumPy the points arrive as nested lists and the result is plain numbers
        monkeypatch.setitem(sys.modules, "numpy", None)
        res = rl.cubature(lambda x: [p[0] * p[1] for p in x], [0, 0], [1, 1], rule="genz-malik")
        assert res.estimate == approx(0.25) and res.success is True and isinstance(res.error, float)
        assert res.regions[0].a == [0.0, 0.0]

    def test_13(self):
        # Enough values per round to build the regions on the crate pool: each component is
        # still summed in order on one thread, so a call gives the same result every time
        c = np.linspace(-1, 1, 8193)
        f = lambda x: np.exp(c * x.sum(axis=1)[:, None])
        res = rl.cubature(f, [0, 0], [1, 1], rule="genz-malik")
        want = np.where(c == 0, 1.0, np.expm1(c) / np.where(c == 0, 1, c))**2
        assert res.success and res.subdivisions > 0
        assert np.allclose(res.estimate, want, rtol=1e-9, atol=0)
        again = rl.cubature(f, [0, 0], [1, 1], rule="genz-malik")
        assert (again.estimate == res.estimate).all() and (again.error == res.error).all()

    def test_14(self):
        # The error estimate is summed on its own, with compensation: subtracting two plain
        # sums of 194481 points left ~4e-14 of rounding in it, where the true error is ~3e-16
        res = rl.cubature(lambda x: np.exp(0.3 * x.sum(axis=1)), [-1] * 4, [1] * 4, rtol=1e-14, max_subdivisions=0)
        assert res.success and res.error <= 2e-15 * abs(res.estimate)
        assert res.estimate == approx((2 * math.sinh(0.3) / 0.3)**4, rel = 1e-14)

    def test_15(self):
        # A region stops splitting before rounding would put a point on its end, here the cut
        # at a singularity that refinement can never resolve
        seen = []
        def f(x):
            seen.append(x[:, 0].copy())
            return np.abs(x[:, 0] - 1 / 3)**-0.9
        res = rl.cubature(f, [0], [1], points=[[1 / 3]])
        x = np.concatenate(seen)
        assert res.status == "not_converged" and not (x == 1 / 3).any() and math.isfinite(res.estimate)
        # Finite limits whose difference overflows
        res = rl.cubature(lambda x: np.full(len(x), 1e-10), [-1e308], [1e308], max_subdivisions=0)
        assert res.estimate == approx(2e298)

    def test_16(self):
        # A tolerance that rounding puts out of reach stops as soon as the error is down to
        # rounding, not after max_subdivisions splits; one within reach is still met
        f = lambda x: np.exp(x.sum(axis=1))
        res = rl.cubature(f, [0, 0], [1, 1], rtol=0)
        assert res.status == "not_converged" and res.subdivisions < 10
        assert res.estimate == approx((math.e - 1)**2, rel = 1e-14)
        res = rl.cubature(f, [0, 0], [1, 1], rule="genz-malik", rtol=0)
        assert res.status == "not_converged" and res.subdivisions < 10000
        assert res.estimate == approx((math.e - 1)**2, rel = 1e-13)
        assert rl.cubature(f, [0, 0], [1, 1], rtol=1e-13).success

    def test_17(self):
        # A round of more than 2^22 values (points times components) reaches f in several
        # calls, whole regions to each, and gives what one call would
        c = np.linspace(0, 1, 1 << 18)
        sizes = []
        def f(x):
            sizes.append(len(x))
            return np.exp(c * x[:, :1])
        res = rl.cubature(f, [0, 0], [1, 1], rule="genz-malik", rtol=0, max_subdivisions=1)
        assert sizes == [17, 17, 17] and res.subdivisions == 1 and res.nfev == 51
        want = np.where(c == 0, 1.0, np.expm1(c) / np.where(c == 0, 1, c))
        assert np.allclose(res.estimate, want, rtol=1e-6, atol=0)
        # Each region is what integrating it on its own gives, to the bit
        for r in res.regions:
            one = rl.cubature(f, r.a, r.b, rule="genz-malik", max_subdivisions=0)
            assert np.array_equal(one.estimate, r.estimate) and np.array_equal(one.error, r.error)
        # Until f has shown how many components it returns, a call takes one region only
        sizes.clear()
        rl.cubature(lambda x: sizes.append(len(x)) or x[:, 0], [0, 0], [1, 1], rule="genz-malik",
                    points=[[0.5, 0.5]], max_subdivisions=0)
        assert sizes == [17, 51]

#-----------------------------------------------------------------------------#
# ---- INTEGRATIONWARNING
#-----------------------------------------------------------------------------#
class TestIntegrationWarning:
    def test_01(self):
        assert issubclass(rl.IntegrationWarning, UserWarning)
        assert rl.IntegrationWarning.__module__ == "rustylab.integrate"
