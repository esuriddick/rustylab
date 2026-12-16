#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import sys
import math
import pytest
from rustylab import optimize as rl

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6

#-----------------------------------------------------------------------------#
# ---- HELPERS
#-----------------------------------------------------------------------------#
def summary(info):
    return (info.root, info.iterations, info.function_calls, info.flag, info.method)

def f_cubic_and_derivs(x):
    """x^3 - 1 with its first and second derivatives, in one call"""
    return x**3 - 1, 3 * x**2, 6 * x

def f_quadratic(x, a):
    """x^2 - a, root at sqrt(a)"""
    return x**2 - a

def f_quadratic_prime(x, a):
    return 2 * x

def f_quadratic_prime2(x, a):
    return 2.0

def f_cubic(x):
    """x^3 - 1, root at 1"""
    return x**3 - 1

def f_cubic_prime(x):
    return 3 * x**2

def f_cubic_prime2(x):
    return 6 * x

def f_trig(x, a):
    """sin(x) - a, root at arcsin(a)"""
    return math.sin(x) - a

def f_trig_prime(x, a):
    return math.cos(x)

def f_trig_prime2(x, a):
    return -math.sin(x)

def f_two_args(x, a, b):
    """x^2 + b*x - a, root via quadratic formula"""
    return x**2 + b * x - a

def f_two_args_prime(x, a, b):
    return 2 * x + b

def f_two_args_prime2(x, a, b):
    return 2.0

#-----------------------------------------------------------------------------#
# ---- BISECT(f, a, b, args = None, xtol = 2e-12, rtol = 4.0 * EPS, maxiter = 100, full_output = False, disp = True)
#-----------------------------------------------------------------------------#
class Testbisect:
    def test_01(self):
        # Roots inside the bracket, whichever way round it is given
        assert rl.bisect(f_cubic, 0.0, 2.0) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.bisect(f_cubic, 2.0, 0.0) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.bisect(f_trig, 0.0, 1.5, args=(0.5,)) == pytest.approx(math.asin(0.5), abs = abs_thresh, rel = rel_thresh)

    def test_02(self):
        # Every form of args: scalar, tuple, list, several values
        expected = math.sqrt(8)
        assert rl.bisect(f_quadratic, 0.0, 5.0, args=8) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.bisect(f_quadratic, 0.0, 5.0, args=(8.0,)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.bisect(f_quadratic, 0.0, 5.0, args=[8.0]) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        a, b = 5.0, 2.0
        expected = (-b + math.sqrt(b**2 + 4 * a)) / 2
        assert rl.bisect(f_two_args, 0.0, 5.0, args=(a, b)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

    def test_03(self):
        # Exact iteration and call counts: 2 calls for the ends, then 1 per iteration
        _, info = rl.bisect(f_quadratic, 0.0, 5.0, args=8, full_output=True)
        assert (info.iterations, info.function_calls) == (42, 44)
        assert info.root == 2.8284271247461903
        _, info = rl.bisect(lambda x: x**20 - 1, 0.0, 1.5, full_output=True)
        assert (info.iterations, info.function_calls) == (40, 42)
        assert info.root == 1.0

    def test_04(self):
        # A midpoint that is an exact root stops at once
        _, info = rl.bisect(f_cubic, 0.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 1, 3)

    def test_05(self):
        # An end that is an exact root: no iterations at all
        _, info = rl.bisect(lambda x: x - 1.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 0, 2)
        _, info = rl.bisect(lambda x: x - 2.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.0, 0, 2)
        _, info = rl.bisect(lambda x: x - 1.0, 1.0, 2.0, maxiter=0, full_output=True)
        assert info.converged

    def test_06(self):
        # Same sign at both ends, including two values whose product underflows
        with pytest.raises(ValueError, match="must have different signs"):
            rl.bisect(lambda x: x**2 + 1, 0.0, 2.0)
        with pytest.raises(ValueError, match="must have different signs"):
            rl.bisect(lambda x: 1e-200, 0.0, 2.0)

    def test_07(self):
        # Tolerance and budget validation
        with pytest.raises(ValueError, match=r"^xtol too small \(0 <= 0\)$"):
            rl.bisect(f_cubic, 0.0, 2.0, xtol=0.0)
        with pytest.raises(ValueError, match=r"^xtol too small \(-1e-300 <= 0\)$"):
            rl.bisect(f_cubic, 0.0, 2.0, xtol=-1e-300)
        with pytest.raises(ValueError, match=r"^rtol too small \(1e-17 < 8.88178e-16\)$"):
            rl.bisect(f_cubic, 0.0, 2.0, rtol=1e-17)
        with pytest.raises(ValueError, match="maxiter must be >= 0"):
            rl.bisect(f_cubic, 0.0, 2.0, maxiter=-1)
        with pytest.raises(TypeError):
            rl.bisect(f_cubic, 0.0, 2.0, maxiter=2.5)

    def test_08(self):
        # Budget exhausted: the secant point of the final bracket is reported
        _, info = rl.bisect(f_cubic, 0.25, 2.0, maxiter=3, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.9885649166928638, 3, 5)
        assert not info.converged and info.flag == "convergence error"
        _, info = rl.bisect(f_cubic, 2.0, 0.25, maxiter=3, full_output=True, disp=False)
        assert info.root == 0.9885649166928638
        _, info = rl.bisect(f_cubic, 0.25, 2.0, maxiter=0, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.4657534246575342, 0, 2)
        with pytest.raises(RuntimeError):
            rl.bisect(f_cubic, 0.25, 2.0, maxiter=3)
        with pytest.raises(RuntimeError):
            rl.bisect(f_cubic, 0.25, 2.0, maxiter=3, full_output=True)

    def test_09(self):
        # NaN is a ValueError naming the point, whatever disp and full_output say
        f = lambda x: math.nan if x > 0.6 else x - 0.7
        with pytest.raises(ValueError, match=r"^The function value at x=1.0 is NaN; solver cannot continue.$"):
            rl.bisect(f, 0.0, 1.0)
        with pytest.raises(ValueError, match="x=0.5 is NaN"):
            rl.bisect(lambda x: math.nan if 0.4 < x < 0.6 else x - 0.7, 0.0, 1.0, full_output=True, disp=False)
        with pytest.raises(ValueError, match="x=0.0 is NaN"):
            rl.bisect(lambda x: math.nan, 0.0, 1.0)

    def test_10(self):
        # Callback exceptions keep their type, and stop the run at once
        calls = []
        def f(x):
            calls.append(x)
            if len(calls) == 3:
                raise ZeroDivisionError
            return x - 0.7
        with pytest.raises(ZeroDivisionError):
            rl.bisect(f, 0.0, 1.0)
        assert len(calls) == 3
        with pytest.raises(TypeError):
            rl.bisect(f_quadratic, 0.0, 5.0)  # missing args
        with pytest.raises(ValueError, match="must return a scalar value"):
            rl.bisect(lambda x: "not a number", 0.0, 1.0)

    def test_11(self):
        # Infinite values are signs like any other; only NaN stops the run
        _, info = rl.bisect(lambda x: math.inf if x > 0.6 else x - 0.7, 0.0, 1.0, full_output=True)
        assert info.converged and info.root == pytest.approx(0.6, abs = abs_thresh, rel = rel_thresh)

    def test_12(self):
        # full_output shape and result fields
        root, info = rl.bisect(f_cubic, 0.25, 2.0, full_output=True)
        assert isinstance(info, rl.RootResults)
        assert root == info.root
        assert info.method == "bisect" and info.flag == "converged"

    def test_13(self):
        # A bracket wider than f64::MAX: the ends are halved before subtracting
        _, info = rl.bisect(lambda x: x, -1e308, 1e308, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (0.0, 1, 3)

#-----------------------------------------------------------------------------#
# ---- BRENTH(f, a, b, args = None, xtol = 2e-12, rtol = 4.0 * EPS, maxiter = 100, full_output = False, disp = True)
#-----------------------------------------------------------------------------#
class Testbrenth:
    def test_01(self):
        # Roots inside the bracket, whichever way round it is given
        assert rl.brenth(f_cubic, 0.25, 2.0, xtol=1e-14) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.brenth(f_cubic, 2.0, 0.25, xtol=1e-14) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.brenth(f_trig, 0.0, 1.5, args=(0.5,), xtol=1e-14) == pytest.approx(math.asin(0.5), abs = abs_thresh, rel = rel_thresh)

    def test_02(self):
        # Every form of args: scalar, tuple, list, several values
        expected = math.sqrt(8)
        assert rl.brenth(f_quadratic, 0.0, 5.0, args=8, xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.brenth(f_quadratic, 0.0, 5.0, args=(8.0,), xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.brenth(f_quadratic, 0.0, 5.0, args=[8.0], xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        a, b = 5.0, 2.0
        expected = (-b + math.sqrt(b**2 + 4 * a)) / 2
        assert rl.brenth(f_two_args, 0.0, 5.0, args=(a, b), xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

    def test_03(self):
        # Exact iteration and call counts: 2 calls for the ends, then 1 per iteration
        _, info = rl.brenth(f_quadratic, 0.0, 5.0, args=8, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.8284271247461903, 9, 10)
        _, info = rl.brenth(lambda x: x**20 - 1, 0.0, 1.5, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 13, 14)

    def test_04(self):
        # An end that is an exact root: no iterations at all
        _, info = rl.brenth(lambda x: x - 1.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 0, 2)
        _, info = rl.brenth(lambda x: x - 2.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.0, 0, 2)

    def test_05(self):
        # Same sign at both ends, including two values whose product underflows
        with pytest.raises(ValueError, match="must have different signs"):
            rl.brenth(lambda x: x**2 + 1, 0.0, 2.0)
        with pytest.raises(ValueError, match="must have different signs"):
            rl.brenth(lambda x: 1e-200, 0.0, 2.0)

    def test_06(self):
        # Tolerance and budget validation
        with pytest.raises(ValueError, match=r"^xtol too small \(0 <= 0\)$"):
            rl.brenth(f_cubic, 0.0, 2.0, xtol=0.0)
        with pytest.raises(ValueError, match=r"^rtol too small \(1e-17 < 8.88178e-16\)$"):
            rl.brenth(f_cubic, 0.0, 2.0, rtol=1e-17)
        with pytest.raises(ValueError, match="maxiter must be >= 0"):
            rl.brenth(f_cubic, 0.0, 2.0, maxiter=-1)

    def test_07(self):
        # Budget exhausted: the secant point of the bracket reached is reported
        _, info = rl.brenth(f_cubic, 0.25, 2.0, maxiter=1, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.640363026680274, 1, 3)
        assert not info.converged and info.flag == "convergence error"
        _, info = rl.brenth(f_cubic, 0.25, 2.0, maxiter=3, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.9683878951068879, 3, 5)
        _, info = rl.brenth(f_cubic, 0.25, 2.0, maxiter=0, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.4657534246575342, 0, 2)
        with pytest.raises(RuntimeError):
            rl.brenth(f_cubic, 0.25, 2.0, maxiter=3)

    def test_08(self):
        # Roots far below zero converge as quickly as roots above it
        _, info = rl.brenth(lambda x: math.sin(x / 1000) - 0.3, -3500.0, -2000.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (-3446.2853076051906, 7, 8)

    def test_09(self):
        # NaN is a ValueError naming the point
        with pytest.raises(ValueError, match=r"^The function value at x=0.9826527169829427 is NaN; solver cannot continue.$"):
            rl.brenth(lambda x: math.nan if 0.9 < x < 1.1 else x**3 - 1, 0.0, 2.0)
        with pytest.raises(ValueError, match="x=2.0 is NaN"):
            rl.brenth(lambda x: math.nan if x > 1.5 else x**3 - 1, 0.0, 2.0, full_output=True, disp=False)

    def test_10(self):
        # Callback exceptions keep their type, and stop the run at once
        calls = []
        def f(x):
            calls.append(x)
            if len(calls) == 4:
                raise ZeroDivisionError
            return x**3 - 1
        with pytest.raises(ZeroDivisionError):
            rl.brenth(f, 0.25, 2.0)
        assert len(calls) == 4
        with pytest.raises(TypeError):
            rl.brenth(f_quadratic, 0.0, 5.0)  # missing args

    def test_11(self):
        # A steep, nearly discontinuous function: the bisection safeguard keeps it bracketed
        _, info = rl.brenth(lambda x: math.tanh(50 * (x - 0.77)), -10.0, 10.0, full_output=True)
        assert info.converged and info.root == pytest.approx(0.77, abs = abs_thresh, rel = rel_thresh)
        root, info = rl.brenth(f_cubic, 0.25, 2.0, full_output=True)
        assert root == info.root and info.method == "brenth" and info.flag == "converged"

#-----------------------------------------------------------------------------#
# ---- BRENTQ(f, a, b, args = None, xtol = 2e-12, rtol = 4.0 * EPS, maxiter = 100, full_output = False, disp = True)
#-----------------------------------------------------------------------------#
class Testbrentq:
    def test_01(self):
        # Roots inside the bracket, whichever way round it is given
        assert rl.brentq(f_cubic, 0.25, 2.0, xtol=1e-14) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.brentq(f_cubic, 2.0, 0.25, xtol=1e-14) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.brentq(f_trig, 0.0, 1.5, args=(0.5,), xtol=1e-14) == pytest.approx(math.asin(0.5), abs = abs_thresh, rel = rel_thresh)

    def test_02(self):
        # Every form of args: scalar, tuple, list, several values
        expected = math.sqrt(8)
        assert rl.brentq(f_quadratic, 0.0, 5.0, args=8, xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.brentq(f_quadratic, 0.0, 5.0, args=(8.0,), xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.brentq(f_quadratic, 0.0, 5.0, args=[8.0], xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        a, b = 5.0, 2.0
        expected = (-b + math.sqrt(b**2 + 4 * a)) / 2
        assert rl.brentq(f_two_args, 0.0, 5.0, args=(a, b), xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

    def test_03(self):
        # Exact iteration and call counts: 2 calls for the ends, then 1 per iteration
        _, info = rl.brentq(f_quadratic, 0.0, 5.0, args=8, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.8284271247461903, 9, 10)
        _, info = rl.brentq(lambda x: x**20 - 1, 0.0, 1.5, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 14, 15)

    def test_04(self):
        # An end that is an exact root: no iterations at all
        _, info = rl.brentq(lambda x: x - 1.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 0, 2)
        _, info = rl.brentq(lambda x: x - 2.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.0, 0, 2)

    def test_05(self):
        # Same sign at both ends, including two values whose product underflows
        with pytest.raises(ValueError, match="must have different signs"):
            rl.brentq(lambda x: x**2 + 1, 0.0, 2.0)
        with pytest.raises(ValueError, match="must have different signs"):
            rl.brentq(lambda x: 1e-200, 0.0, 2.0)

    def test_06(self):
        # Tolerance and budget validation
        with pytest.raises(ValueError, match=r"^xtol too small \(0 <= 0\)$"):
            rl.brentq(f_cubic, 0.0, 2.0, xtol=0.0)
        with pytest.raises(ValueError, match=r"^rtol too small \(1e-17 < 8.88178e-16\)$"):
            rl.brentq(f_cubic, 0.0, 2.0, rtol=1e-17)
        with pytest.raises(ValueError, match="maxiter must be >= 0"):
            rl.brentq(f_cubic, 0.0, 2.0, maxiter=-1)

    def test_07(self):
        # Budget exhausted: the secant point of the bracket reached is reported
        _, info = rl.brentq(f_cubic, 0.25, 2.0, maxiter=1, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.640363026680274, 1, 3)
        assert not info.converged and info.flag == "convergence error"
        _, info = rl.brentq(f_cubic, 0.25, 2.0, maxiter=3, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.9683878951068879, 3, 5)
        _, info = rl.brentq(f_cubic, 0.25, 2.0, maxiter=0, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.4657534246575342, 0, 2)
        with pytest.raises(RuntimeError):
            rl.brentq(f_cubic, 0.25, 2.0, maxiter=3)

    def test_08(self):
        # Roots far below zero converge as quickly as roots above it
        _, info = rl.brentq(lambda x: math.sin(x / 1000) - 0.3, -3500.0, -2000.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (-3446.2853076051906, 7, 8)

    def test_09(self):
        # NaN is a ValueError naming the point
        with pytest.raises(ValueError, match=r"^The function value at x=0.9826527169829427 is NaN; solver cannot continue.$"):
            rl.brentq(lambda x: math.nan if 0.9 < x < 1.1 else x**3 - 1, 0.0, 2.0)
        with pytest.raises(ValueError, match="x=2.0 is NaN"):
            rl.brentq(lambda x: math.nan if x > 1.5 else x**3 - 1, 0.0, 2.0, full_output=True, disp=False)

    def test_10(self):
        # Callback exceptions keep their type, and stop the run at once
        calls = []
        def f(x):
            calls.append(x)
            if len(calls) == 4:
                raise ZeroDivisionError
            return x**3 - 1
        with pytest.raises(ZeroDivisionError):
            rl.brentq(f, 0.25, 2.0)
        assert len(calls) == 4
        with pytest.raises(TypeError):
            rl.brentq(f_quadratic, 0.0, 5.0)  # missing args

    def test_11(self):
        # A steep, nearly discontinuous function: the bisection safeguard keeps it bracketed
        _, info = rl.brentq(lambda x: math.tanh(50 * (x - 0.77)), -10.0, 10.0, xtol=1e-14, full_output=True)
        assert info.converged and info.root == pytest.approx(0.77, abs = abs_thresh, rel = rel_thresh)
        root, info = rl.brentq(f_cubic, 0.25, 2.0, full_output=True)
        assert root == info.root and info.method == "brentq" and info.flag == "converged"

#-----------------------------------------------------------------------------#
# ---- FIXED_POINT(func, x0, args = None, xtol = 1e-12, maxiter = 500, method = 'del2')
#-----------------------------------------------------------------------------#
class Testfixed_point:
    def test_01(self):
        # Both methods find the fixed point of cos; del2 in far fewer calls
        dottie = 0.7390851332151607
        assert rl.fixed_point(math.cos, 1.0) == pytest.approx(dottie, abs = abs_thresh, rel = rel_thresh)
        assert rl.fixed_point(math.cos, 1.0, method="iteration") == pytest.approx(dottie, abs = abs_thresh, rel = rel_thresh)
        calls = {"del2": 0, "iteration": 0}
        for method in calls:
            def g(x, method=method):
                calls[method] += 1
                return math.cos(x)
            rl.fixed_point(g, 1.0, method=method)
        assert calls == {"del2": 10, "iteration": 70}

    def test_02(self):
        # args as a tuple, a list, or a single value
        g = lambda x, a: math.sqrt(x + a)
        for args in ((6.0,), [6.0], 6.0):
            assert rl.fixed_point(g, 0.0, args=args) == pytest.approx(3.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.fixed_point(lambda x, a, b: math.sqrt(a * x + b), 1.0, args=(1.0, 2.0)) == pytest.approx(2.0, abs = abs_thresh, rel = rel_thresh)

    def test_03(self):
        # A repelling fixed point: del2 extrapolates onto it, plain iteration runs away
        assert rl.fixed_point(lambda x: 2 * x + 1, 0.0) == -1.0
        with pytest.raises(RuntimeError, match=r"^Failed to converge after 5 iterations, value is 31.0$"):
            rl.fixed_point(lambda x: 2 * x + 1, 0.0, method="iteration", maxiter=5)
        # The test is relative: plain iteration never settles on a fixed point at 0
        with pytest.raises(RuntimeError, match="after 500 iterations"):
            rl.fixed_point(lambda x: x / 2, 1.0, method="iteration")
        assert rl.fixed_point(lambda x: x / 2, 1.0) == 0.0

    def test_04(self):
        # Input validation
        with pytest.raises(ValueError, match=r"^xtol too small \(0 <= 0\)$"):
            rl.fixed_point(math.cos, 1.0, xtol=0.0)
        with pytest.raises(ValueError, match=r"^xtol too small \(-1 <= 0\)$"):
            rl.fixed_point(math.cos, 1.0, xtol=-1.0)
        with pytest.raises(ValueError, match=r"^xtol too small \(nan <= 0\)$"):
            rl.fixed_point(math.cos, 1.0, xtol=math.nan)
        for maxiter in (0, -3):
            with pytest.raises(ValueError, match="^maxiter must be greater than 0$"):
                rl.fixed_point(math.cos, 1.0, maxiter=maxiter)
        with pytest.raises(ValueError, match=r"^method must be 'del2' or 'iteration', not 'Del2'$"):
            rl.fixed_point(math.cos, 1.0, method="Del2")
        with pytest.raises(TypeError):
            rl.fixed_point(math.cos, 1.0, method=2)
        with pytest.raises(TypeError):
            rl.fixed_point(math.cos, "1.0")

    def test_05(self):
        # NaN raises at the point func was evaluated; a callback's own exception passes through
        with pytest.raises(ValueError, match=r"^The function value at x=1.0 is NaN; solver cannot continue.$"):
            rl.fixed_point(lambda x: math.nan, 1.0)
        with pytest.raises(ValueError, match=r"x=2.0 is NaN"):
            rl.fixed_point(lambda x: 2.0 if x == 1.0 else math.nan, 1.0)
        with pytest.raises(ZeroDivisionError):
            rl.fixed_point(lambda x: 1 / 0, 1.0)
        with pytest.raises(ValueError, match="must return a scalar value"):
            rl.fixed_point(lambda x: "x", 1.0)
        with pytest.raises(TypeError):
            rl.fixed_point(lambda x, a: x + a, 1.0)  # missing args

    def test_06(self):
        # A complex start iterates in the complex plane; a real one stays real
        z = rl.fixed_point(lambda z: 0.5 * (z + 1j / z), 1 + 0j)
        assert isinstance(z, complex)
        assert z == pytest.approx((1 + 1j) / math.sqrt(2), abs = abs_thresh, rel = rel_thresh)
        with pytest.raises(ValueError, match="must return a scalar value"):
            rl.fixed_point(lambda x: 0.5 * (x + 1j / x), 1.0)

    def test_07(self):
        # An array x0 is solved elementwise, each element ending where its scalar run does
        np = pytest.importorskip("numpy")
        a = np.array([[2.0, 6.0], [12.0, 20.0]])
        shapes = []
        def g(x, a):
            shapes.append(x.shape)
            return np.sqrt(x + a)
        for method in ("del2", "iteration"):
            points = rl.fixed_point(g, np.zeros_like(a), args=(a,), method=method)
            assert isinstance(points, np.ndarray) and points.shape == a.shape
            assert np.allclose(points, [[2.0, 3.0], [4.0, 5.0]], rtol=1e-7, atol=0)
            assert points.tolist() == [
                [rl.fixed_point(lambda x, c: math.sqrt(x + c), 0.0, args=(c,), method=method) for c in row]
                for row in a.tolist()
            ]
        assert set(shapes) == {a.shape}

    def test_08(self):
        # An array run raises if any element fails, and on a NaN at any element
        np = pytest.importorskip("numpy")
        k = np.array([0.5, 2.0])
        with pytest.raises(RuntimeError, match=r"^Failed to converge after 50 iterations, value is \["):
            rl.fixed_point(lambda x: k * x + 1, np.zeros(2), method="iteration", maxiter=50)
        with pytest.raises(ValueError, match=r"x=1.5 is NaN"):
            rl.fixed_point(lambda x: np.where(x > 1, np.nan, np.cos(x)), np.array([1.5, 0.5]))
        assert rl.fixed_point(math.cos, np.array([])).shape == (0,)

    def test_09(self, monkeypatch):
        # Without NumPy, an array start is a flat sequence and comes back as a list
        monkeypatch.setitem(sys.modules, "numpy", None)
        points = rl.fixed_point(lambda x: [math.cos(v) for v in x], [1.0, 0.5])
        assert isinstance(points, list)
        assert points == [rl.fixed_point(math.cos, v) for v in (1.0, 0.5)]

    def test_10(self):
        # Aitken's step neither overflows nor underflows at extreme scales
        assert rl.fixed_point(lambda x: 0.5 * x + 1e200, 0.0) == pytest.approx(2e200, abs = abs_thresh, rel = rel_thresh)
        assert rl.fixed_point(lambda x: 0.5 * x, 1e-200) == 0.0
        assert rl.fixed_point(lambda x: 0.5 * x + 1e-200, 0.0) == pytest.approx(2e-200, abs = 0, rel = rel_thresh)

    def test_11(self):
        # Past the parallel threshold, every element still ends where its scalar run does
        np = pytest.importorskip("numpy")
        a = np.linspace(1.0, 50.0, 1 << 17)
        for method in ("del2", "iteration"):
            points = rl.fixed_point(lambda x, a: np.sqrt(x + a), np.zeros_like(a), args=(a,), method=method)
            idx = [0, 1, 4097, len(a) // 2, len(a) - 1]
            assert [points[i] for i in idx] == [
                rl.fixed_point(lambda x, c: math.sqrt(x + c), 0.0, args=(float(a[i]),), method=method) for i in idx
            ]

#-----------------------------------------------------------------------------#
# ---- NEWTON(func, x0, fprime = None, args = None, tol = 1e-12, maxiter = 100, fprime2 = None, x1 = None, rtol = 4.0 * EPS, full_output = false, disp = True)
#-----------------------------------------------------------------------------#
class Testnewton:
    def test_01(self):
        # Secant Method
        assert rl.newton(f_cubic, 1.5) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_cubic, 1.5, fprime=f_cubic_prime) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

        # Halley's Method
        assert rl.newton(f_cubic, 1.5, fprime=f_cubic_prime, fprime2=f_cubic_prime2) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

    def test_02(self):
        # Secant Method
        assert rl.newton(f_quadratic, 3.0, args=8) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=8) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

        # Halley's Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, fprime2=f_quadratic_prime2, args=8) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

    def test_03(self):
        # Secant Method
        assert rl.newton(f_quadratic, 3.0, args=(8.0,)) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=(8.0,)) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

        # Halley's Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, fprime2=f_quadratic_prime2, args=(8.0,)) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

    def test_04(self):
        # Secant Method
        assert rl.newton(f_quadratic, 3.0, args=[8.0]) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=[8.0]) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

        # Halley's Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, fprime2=f_quadratic_prime2, args=[8.0]) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

    def test_05(self):
        # x^2 + 2x - 8 = 0  →  positive root = 2.0
        a, b     = 8.0, 2.0
        expected = (-b + math.sqrt(b**2 + 4 * a)) / 2.0

        # Secant Method
        assert rl.newton(f_two_args, 3.0, args=(a, b)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_two_args, 3.0, fprime=f_two_args_prime, args=(a, b)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

        # Halley's Method
        assert rl.newton(f_two_args, 3.0, fprime=f_two_args_prime, fprime2=f_two_args_prime2, args=(a, b)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

    def test_06(self):
        a        = 0.5
        expected = math.asin(a)

        # Secant Method
        assert rl.newton(f_trig, 1.0, args=(a,)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_trig, 1.0, fprime=f_trig_prime, args=(a,)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

        # Halley's Method
        assert rl.newton(f_trig, 1.0, fprime=f_trig_prime, fprime2=f_trig_prime2, args=(a,)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

    def test_07(self):
        assert rl.newton(f_cubic, 1.5, tol=1e-6, rtol=1e-6) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=(8.0,), tol=1e-6, rtol=1e-6) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

    def test_08(self):
        assert rl.newton(f_cubic, 1.5, x1=2.0) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.newton(f_quadratic, 3.0, x1=4.0, args=(8.0,)) == pytest.approx(math.sqrt(8), abs = abs_thresh, rel = rel_thresh)

    def test_09(self):
        with pytest.raises(RuntimeError):
            rl.newton(f_cubic, 1.5, maxiter=2, disp=True)

    def test_10(self):
        result = rl.newton(f_cubic, 1.5, maxiter=2, disp=False)
        assert isinstance(result, float)

    def test_11(self):
        with pytest.raises(TypeError):
            rl.newton(f_quadratic, 3.0) # missing args
        with pytest.raises(TypeError):
            rl.newton(f_quadratic, 3.0, args=(8.0, 99.0)) # too many args

    def test_12(self):
        # Secant Method
        assert rl.newton(lambda x: x**3 - 1, 1.5) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

        # Halley's Method
        assert rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

    def test_13(self):
        # full_output defaults to False — the return stays a bare float
        assert isinstance(rl.newton(f_cubic, 1.5), float)
        assert isinstance(rl.newton(f_cubic, 1.5, fprime=f_cubic_prime), float)

    def test_14(self):
        # Converged run, one per method
        root, info = rl.newton(f_cubic, 1.5, full_output=True)
        assert root == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert isinstance(info, rl.RootResults)
        assert info.root == root
        assert info.converged is True
        assert info.flag == "converged"
        assert info.method == "secant"
        # Secant evaluates func once to seed x_prev, then once per iteration
        assert info.function_calls == info.iterations + 1

        root, info = rl.newton(f_cubic, 1.5, fprime=f_cubic_prime, full_output=True)
        assert info.method == "newton"
        assert info.function_calls == 2 * info.iterations

        root, info = rl.newton(f_cubic, 1.5, fprime=f_cubic_prime,
            fprime2=f_cubic_prime2, full_output=True)
        assert info.method == "halley"
        assert info.function_calls == 3 * info.iterations

    def test_15(self):
        # Iteration budget exhausted — reported, not raised, because disp=False
        root, info = rl.newton(f_cubic, 1.5, maxiter=2, full_output=True, disp=False)
        assert isinstance(root, float)
        assert info.converged is False
        assert info.flag == "convergence error"
        assert info.iterations == 2
        assert info.root == root

    def test_16(self):
        # Zero derivative: x^2 + 1 has f'(0) = 0 while f(0) = 1, so Newton cannot step
        _, info = rl.newton(lambda x: x**2 + 1, 0.0, fprime=lambda x: 2 * x,
            full_output=True, disp=False)
        assert info.converged is False
        assert info.flag == "convergence error"
        assert info.iterations == 1
        assert info.method == "newton"
        # x^2 also has f'(0) = 0, but 0 is its root: that is a success, found without a step
        _, info = rl.newton(lambda x: x**2, 0.0, fprime=lambda x: 2 * x,
            full_output=True, disp=False)
        assert (info.converged, info.root, info.iterations, info.function_calls) == (True, 0.0, 0, 1)

    def test_17(self):
        # disp outranks full_output — a failed run still raises
        with pytest.raises(RuntimeError):
            rl.newton(f_cubic, 1.5, maxiter=2, full_output=True, disp=True)

        # repr is informative
        _, info = rl.newton(f_cubic, 1.5, full_output=True)
        text = repr(info)
        for key in ("converged", "flag", "function_calls", "iterations", "method", "root"):
            assert key in text

    def test_18(self):
        # A raising callback outranks both: full_output=True and dis=False must
        # not convert a Python-side failure into a RootResults
        with pytest.raises(TypeError):
            rl.newton(f_quadratic, 3.0, full_output=True, disp=False) # missing args

    def test_19(self):
        # Callback exceptions keep their type, whichever derivative raised them
        with pytest.raises(ZeroDivisionError):
            rl.newton(lambda x: 1 / 0, 1.5)
        with pytest.raises(KeyError):
            rl.newton(f_cubic, 1.5, fprime = lambda x: {}["k"])
        with pytest.raises(ZeroDivisionError):
            rl.newton(f_cubic, 1.5, fprime = f_cubic_prime, fprime2 = lambda x: 1 / 0)

    def test_20(self):
        # A callback that returns something other than a number
        with pytest.raises(ValueError, match = "must return a scalar value"):
            rl.newton(lambda x: "not a number", 1.5)

    def test_21(self):
        # An exact root stops Newton and Halley before the derivatives are evaluated
        _, info = rl.newton(lambda x: x - 1.0, 1.0, fprime=lambda x: 1.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 0, 1)
        _, info = rl.newton(lambda x: x - 1.0, 1.0, fprime=lambda x: 1.0, fprime2=lambda x: 0.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 0, 1)
        # Hit mid-run: one full step to x = 3, then f(3) == 0 costs a single call
        _, info = rl.newton(lambda x: x - 3.0, 0.0, fprime=lambda x: 1.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls, info.converged) == (3.0, 1, 3, True)

    def test_22(self):
        # Input validation
        with pytest.raises(ValueError, match=r"^tol too small \(0 <= 0\)$"):
            rl.newton(f_cubic, 1.5, tol=0.0)
        with pytest.raises(ValueError, match=r"^tol too small \(-1e-08 <= 0\)$"):
            rl.newton(f_cubic, 1.5, tol=-1e-8)
        with pytest.raises(ValueError, match="^maxiter must be greater than 0$"):
            rl.newton(f_cubic, 1.5, maxiter=0)
        with pytest.raises(ValueError, match="^maxiter must be greater than 0$"):
            rl.newton(f_cubic, 1.5, maxiter=-1)
        with pytest.raises(ValueError, match="^x1 and x0 must be different$"):
            rl.newton(f_cubic, 1.5, x1=1.5)
        # x1 only matters to the secant method
        assert rl.newton(f_cubic, 1.5, fprime=f_cubic_prime, x1=1.5) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        # The same checks apply through root_scalar
        with pytest.raises(ValueError, match="^x1 and x0 must be different$"):
            rl.root_scalar(f_cubic, x0=1.5, x1=1.5)
        with pytest.raises(ValueError, match="^maxiter must be greater than 0$"):
            rl.root_scalar(f_cubic, x0=1.5, fprime=f_cubic_prime, maxiter=0)
        with pytest.raises(ValueError, match=r"^tol too small \(0 <= 0\)$"):
            rl.root_scalar(f_cubic, x0=1.5, fprime=f_cubic_prime, options={"tol": 0.0})

    def test_23(self):
        # Secant: f(x1) an exact root stops at once; an infinite f(x1) is not a false root at x0
        _, info = rl.newton(lambda x: x * (x - 1), 1.0, x1=0.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls, info.converged) == (0.0, 0, 1, True)
        _, info = rl.newton(lambda x: math.inf if x == 2.0 else x - 3.0, 1.0, x1=2.0,
                            full_output=True, disp=False)
        assert not info.converged

        # Halley takes the plain Newton step where |adj| >= 1 (adj ≈ 5.67 at x0 = -0.5)
        _, info = rl.newton(lambda x: x**3 - 2, -0.5, fprime=lambda x: 3 * x**2,
                            fprime2=lambda x: 6 * x, maxiter=1, full_output=True, disp=False)
        assert info.root == pytest.approx(-0.5 + 2.125 / 0.75, abs = abs_thresh, rel = rel_thresh)

    def test_24(self):
        # An array x0 is solved elementwise: callbacks see the whole array, and
        # each element ends exactly where the scalar run from it does
        np = pytest.importorskip("numpy")
        a = np.array([[4.0, 9.0], [16.0, 2.0]])
        shapes = []
        def f(x, a):
            shapes.append(x.shape)
            return x**2 - a
        roots = rl.newton(f, np.ones_like(a), fprime=lambda x, a: 2 * x, args=(a,))
        assert isinstance(roots, np.ndarray) and roots.shape == a.shape
        assert set(shapes) == {a.shape}
        assert np.allclose(roots, np.sqrt(a), rtol=rel_thresh, atol=0)
        x0, args = np.array([3.0, 5.0]), np.array([8.0, 20.0])
        for kwargs in ({}, {"fprime": f_quadratic_prime},
                       {"fprime": f_quadratic_prime, "fprime2": f_quadratic_prime2}):
            roots = rl.newton(f_quadratic, x0, args=(args,), **kwargs)
            assert roots.tolist() == [rl.newton(f_quadratic, x, args=(c,), **kwargs) for x, c in zip(x0, args)]

    def test_25(self):
        # full_output on an array gives SciPy's (root, converged, zero_der) named tuple
        np = pytest.importorskip("numpy")
        res = rl.newton(lambda x: x**2 - 1, np.array([0.0, 2.0]), fprime=lambda x: 2 * x,
                        full_output=True, disp=False)
        assert res._fields == ("root", "converged", "zero_der")
        assert res.converged.tolist() == [False, True]
        assert res.zero_der.tolist() == [True, False]
        assert res.root[1] == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

    def test_26(self):
        # disp on an array: partial failures warn, total failure raises
        np = pytest.importorskip("numpy")
        with pytest.warns(RuntimeWarning, match="^some derivatives were zero$"):
            rl.newton(lambda x: x**2 - 1, np.array([0.0, 2.0]), fprime=lambda x: 2 * x)
        with pytest.warns(RuntimeWarning, match="^some failed to converge after 2 iterations$"):
            rl.newton(f_cubic, np.array([1.0 + 1e-14, 50.0]), fprime=f_cubic_prime, maxiter=2)
        with pytest.raises(RuntimeError, match="^all failed to converge after 2 iterations$"):
            rl.newton(f_cubic, np.array([40.0, 50.0]), fprime=f_cubic_prime, maxiter=2)

    def test_27(self):
        # A complex start searches the complex plane, with every method
        for kwargs in ({}, {"fprime": lambda z: 2 * z},
                       {"fprime": lambda z: 2 * z, "fprime2": lambda z: 2}):
            z = rl.newton(lambda z: z**2 + 1, 0.5 + 0.5j, **kwargs)
            assert isinstance(z, complex) and abs(z**2 + 1) < 1e-12
        root, info = rl.newton(lambda z: z**2 + 1, 0.5 - 0.5j, fprime=lambda z: 2 * z, full_output=True)
        assert info.converged and isinstance(info.root, complex) and info.root == root
        assert abs(root + 1j) < 1e-12
        # A complex x1 moves a real x0 into the complex plane
        z = rl.newton(lambda z: z**2 + 1, 0.5, x1=0.5j)
        assert isinstance(z, complex) and abs(z**2 + 1) < 1e-12

    def test_28(self):
        # Complex arrays, and the errors at the edges of the new inputs
        np = pytest.importorskip("numpy")
        roots = rl.newton(lambda z: z**2 + 1, np.array([0.5 + 0.5j, 0.5 - 0.5j]), fprime=lambda z: 2 * z)
        assert roots.dtype == np.complex128 and np.allclose(roots, [1j, -1j])
        with pytest.raises(TypeError, match="must be real or complex numbers"):
            rl.newton(f_cubic, "1.5")
        with pytest.raises(ValueError, match="same shape as x0"):
            rl.newton(f_cubic, np.array([1.5, 2.0]), x1=np.array([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match="^x1 and x0 must be different$"):
            rl.newton(f_cubic, np.array([1.5, 2.0]), x1=np.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="is NaN"):
            rl.newton(lambda x: np.where(x > 0, x - 1, np.nan), np.array([1.5, -1.0]), fprime=lambda x: 1.0)

    def test_29(self):
        # What a real array run refuses from its callbacks, and from x0
        np = pytest.importorskip("numpy")
        with pytest.raises(ValueError, match="start from a complex x0"):
            rl.newton(lambda x: x + 1j, np.ones(2), fprime=lambda x: 1.0)
        x0 = np.arange(1.0, 7.0).reshape(2, 3)
        with pytest.raises(ValueError, match="must return an array of x0's shape"):
            rl.newton(lambda x: (x - 1).T, x0, fprime=lambda x: 1.0, disp=False)
        for bad in (None, [1.5, None]):
            with pytest.raises(TypeError, match="must be real or complex numbers"):
                rl.newton(f_cubic, bad)

    def test_30(self):
        # disp on an array: no element converging raises, whatever stopped them
        np = pytest.importorskip("numpy")
        with pytest.raises(RuntimeError, match="^no element converged: all derivatives were zero$"):
            rl.newton(lambda x: x**2 - 1, np.array([0.0, 0.0]), fprime=lambda x: 2 * x)

    def test_31(self):
        # Complex division stays exact next to overflow, and RootResults exposes only its fields
        k = 1e308 * (1 + 1j)
        root, info = rl.newton(lambda z: k * (z - 2), 3 + 0j, fprime=lambda z: k, full_output=True)
        assert info.converged and root == 2
        assert not hasattr(info, "root_object")

    def test_32(self, monkeypatch):
        # Without NumPy, as with it, an array start is a sequence and nothing else
        monkeypatch.setitem(sys.modules, "numpy", None)
        for bad in ("", "1.5", b"12", {2.0: 1}, {2.0, 3.0}, (v for v in [2.0, 3.0])):
            with pytest.raises(TypeError, match="must be real or complex numbers"):
                rl.newton(lambda x: [v - 1 for v in x], bad, fprime=lambda x: 1.0)
        for good in ([2.0, 3.0], (2.0, 3.0), range(2, 4)):
            assert rl.newton(lambda x: [v - 1 for v in x], good, fprime=lambda x: 1.0) == [1.0, 1.0]

    def test_33(self):
        # A NaN at one element raises, unless disp=False asks for each outcome
        np = pytest.importorskip("numpy")
        f = lambda x: np.where(x > 0, x - 1, np.nan)
        x0 = np.array([1.5, -1.0])
        with pytest.raises(ValueError, match="is NaN"):
            rl.newton(f, x0, fprime=lambda x: 1.0)
        res = rl.newton(f, x0, fprime=lambda x: 1.0, full_output=True, disp=False)
        assert res.root.tolist() == [1.0, -1.0]
        assert res.converged.tolist() == [True, False]
        assert res.zero_der.tolist() == [False, False]
        # A scalar start keeps raising: it has no other elements to protect
        with pytest.raises(ValueError, match="is NaN"):
            rl.newton(lambda x: math.nan, 1.0, fprime=lambda x: 1.0, disp=False)

    def test_34(self):
        # Secant values of opposite sign near overflow: their difference is not
        # finite, which must not read as a zero step
        np = pytest.importorskip("numpy")
        assert rl.newton(math.sinh, 710.0, x1=-710.0) == pytest.approx(0.0, abs = abs_thresh)
        assert rl.newton(lambda z: 1.7e308 * z, 1.0 + 0j, x1=-1.0 + 0j) == pytest.approx(0.0, abs = abs_thresh)
        roots = rl.newton(np.sinh, np.array([710.0, 1.0]), x1=np.array([-710.0, 2.0]))
        assert np.allclose(roots, 0.0, rtol=0, atol=abs_thresh)

    def test_35(self):
        # Past the parallel threshold each element still ends where its scalar run does
        np = pytest.importorskip("numpy")
        a = np.linspace(2.0, 1000.0, 1 << 17)
        x0 = np.full_like(a, 100.0)
        for kwargs in ({}, {"fprime": f_quadratic_prime},
                       {"fprime": f_quadratic_prime, "fprime2": f_quadratic_prime2}):
            roots = rl.newton(f_quadratic, x0, args=(a,), **kwargs)
            assert roots[::997].tolist() == [rl.newton(f_quadratic, 100.0, args=(c,), **kwargs) for c in a[::997]]
        def f_parts(x, a):
            re, im = np.real(x), np.imag(x)
            return (re * re - im * im - a) + 1j * (2 * re * im)
        x0 = np.full(a.shape, 100.0 + 1.0j)
        for kwargs in ({}, {"fprime": f_quadratic_prime},
                        {"fprime": f_quadratic_prime, "fprime2": f_quadratic_prime2}):
            roots = rl.newton(f_parts, x0, args=(a,), **kwargs)
            assert roots[::997].tolist() == [rl.newton(f_parts, 100.0 + 1.0j, args=(float(c),), **kwargs) for c in a[::997]]

    def test_36(self):
        # An array or slice a callback keeps does not move in later rounds
        np = pytest.importorskip("numpy")
        for x0 in (np.linspace(0.5, 3.0, 50), np.linspace(0.5, 3.0, 50) + 0.5j):
            kept, snapshots = [], []
            def f(x):
                kept.extend([x, x[1:]])
                snapshots.extend([x.copy(), x[1:].copy()])
                return x**2 + 1
            rl.newton(f, x0, fprime=lambda x: 2 * x, disp=False)
            assert len(kept) > 4
            for now, then in zip(kept, snapshots):
                assert now.tobytes() == then.tobytes()

    @pytest.mark.filterwarnings("ignore::DeprecationWarning")
    def test_37(self):
        # Neither the values, the shape nor the flags of `x` reach the next round
        np = pytest.importorskip("numpy")
        for x0 in (np.linspace(0.5, 3.0, 50), np.linspace(0.5, 3.0, 50) + 0.5j):
            def f(x):
                assert x.shape == (50,) and x.flags.writeable
                value = x**2 - 2
                x *= 3.0
                x.flags.writeable = False
                x.shape = (5, 10)
                return value.ravel()
            expected = rl.newton(lambda x: x**2 - 2, x0, fprime=lambda x: 2 * x, disp=False)
            assert rl.newton(f, x0, fprime=lambda x: 2 * x, disp=False).tobytes() == expected.tobytes()

    def test_38(self):
        # Exact roots at every start: `fprime` is never needed
        np = pytest.importorskip("numpy")
        calls = []
        def fprime(x):
            calls.append(1)
            return 2 * x
        roots = rl.newton(lambda x: x**2 - 4, np.array([2.0, -2.0]), fprime=fprime)
        assert roots.tolist() == [2.0, -2.0] and not calls

    def test_39(self):
        # An empty start calls nothing and keeps its shape
        np = pytest.importorskip("numpy")
        def f(x):
            raise AssertionError("called")
        for x0 in (np.array([]), np.array([], dtype=complex), np.zeros((0, 3))):
            for kwargs in ({}, {"fprime": f}, {"fprime": f, "fprime2": f}):
                assert rl.newton(f, x0, **kwargs).shape == x0.shape

    def test_40(self):
        # A negative rtol tightens the test by exactly |x|, in the complex plane too
        _, info = rl.newton(lambda z: 8.3e-4 + 0j, 1 + 1j, fprime=lambda z: 1 + 0j,
                            tol=1e-3, rtol=-1e-4, full_output=True, disp=False, maxiter=20)
        assert info.converged and info.iterations == 1

    def test_41(self, monkeypatch):
        # Without NumPy, an array start crosses as lists and ends as its scalar runs do
        monkeypatch.setitem(sys.modules, "numpy", None)
        seen = []
        def f(x):
            seen.append(type(x))
            return [v**2 - 2 for v in x]
        fprime = lambda x: [2 * v for v in x]
        for start in ([1.0, 3.0, 0.0], [1 + 1j, 3 + 0j, 0j]):
            res = rl.newton(f, start, fprime=fprime, full_output=True, disp=False)
            expected = [rl.newton(lambda x: x**2 - 2, v, fprime=lambda x: 2 * x, full_output=True, disp=False) for v in start]
            assert res.root == [r for r, _ in expected]
            assert res.converged == [i.converged for _, i in expected]
            assert res.zero_der == [False, False, True]
        assert set(seen) == {list}
        assert rl.newton(f, []) == []

#-----------------------------------------------------------------------------#
# ---- RIDDER(f, a, b, args = None, xtol = 2e-12, rtol = 4.0 * EPS, maxiter = 100, full_output = False, disp = True)
#-----------------------------------------------------------------------------#
class Testridder:
    def test_01(self):
        # Roots inside the bracket, whichever way round it is given
        assert rl.ridder(f_cubic, 0.25, 2.0) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.ridder(f_cubic, 2.0, 0.25) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.ridder(f_trig, 0.0, 1.5, args=(0.5,), xtol=1e-14) == pytest.approx(math.asin(0.5), abs = abs_thresh, rel = rel_thresh)

    def test_02(self):
        # Every form of args: scalar, tuple, list, several values
        expected = math.sqrt(8)
        assert rl.ridder(f_quadratic, 0.0, 5.0, args=8) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.ridder(f_quadratic, 0.0, 5.0, args=(8.0,)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.ridder(f_quadratic, 0.0, 5.0, args=[8.0]) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        a, b = 5.0, 2.0
        expected = (-b + math.sqrt(b**2 + 4 * a)) / 2
        assert rl.ridder(f_two_args, 0.0, 5.0, args=(a, b)) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

    def test_03(self):
        # Exact iteration and call counts: 2 calls for the ends, then 2 per iteration
        _, info = rl.ridder(f_quadratic, 0.0, 5.0, args=8, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.8284271247461903, 5, 12)
        _, info = rl.ridder(lambda x: x**20 - 1, 0.0, 1.5, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 7, 16)

    def test_04(self):
        # A midpoint that is an exact root stops before the interpolated point
        _, info = rl.ridder(f_cubic, 0.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 1, 3)

    def test_05(self):
        # An end that is an exact root: no iterations at all
        _, info = rl.ridder(lambda x: x - 1.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 0, 2)
        _, info = rl.ridder(lambda x: x - 2.0, 1.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.0, 0, 2)

    def test_06(self):
        # Same sign at both ends, including two values whose product underflows
        with pytest.raises(ValueError, match="must have different signs"):
            rl.ridder(lambda x: x**2 + 1, 0.0, 2.0)
        with pytest.raises(ValueError, match="must have different signs"):
            rl.ridder(lambda x: 1e-200, 0.0, 2.0)

    def test_07(self):
        # Tolerance and budget validation
        with pytest.raises(ValueError, match=r"^xtol too small \(0 <= 0\)$"):
            rl.ridder(f_cubic, 0.0, 2.0, xtol=0.0)
        with pytest.raises(ValueError, match=r"^rtol too small \(1e-17 < 8.88178e-16\)$"):
            rl.ridder(f_cubic, 0.0, 2.0, rtol=1e-17)
        with pytest.raises(ValueError, match="maxiter must be >= 0"):
            rl.ridder(f_cubic, 0.0, 2.0, maxiter=-1)

    def test_08(self):
        # Budget exhausted: the secant point of the bracket reached is reported
        _, info = rl.ridder(f_cubic, 0.25, 2.0, maxiter=1, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.9983183647018973, 1, 4)
        assert not info.converged and info.flag == "convergence error"
        _, info = rl.ridder(f_cubic, 0.25, 2.0, maxiter=2, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.9999991156923743, 2, 6)
        # With no iterations, the secant point of the starting bracket
        _, info = rl.ridder(f_cubic, 0.25, 2.0, maxiter=0, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (0.4657534246575342, 0, 2)
        with pytest.raises(RuntimeError):
            rl.ridder(f_cubic, 0.25, 2.0, maxiter=2)

    def test_09(self):
        # Roots far below zero converge: the tolerance is measured on |x|
        _, info = rl.ridder(lambda x: math.sin(x / 1000) - 0.3, -3500.0, -2000.0, full_output=True)
        assert info.converged and info.iterations < 20
        assert info.root == pytest.approx(-1000 * (math.pi + math.asin(0.3)), abs = abs_thresh, rel = rel_thresh)

    def test_10(self):
        # NaN is a ValueError naming the point, at the midpoint or the interpolated point
        with pytest.raises(ValueError, match=r"^The function value at x=1.0 is NaN; solver cannot continue.$"):
            rl.ridder(lambda x: math.nan if 0.9 < x < 1.1 else x**3 - 1, 0.0, 2.0)
        with pytest.raises(ValueError, match="x=0.9855301677622422 is NaN"):
            rl.ridder(lambda x: math.nan if 0.98 < x < 0.99 else x**3 - 1, 0.25, 2.0, full_output=True, disp=False)

    def test_11(self):
        # Callback exceptions keep their type, and stop the run at once
        calls = []
        def f(x):
            calls.append(x)
            if len(calls) == 4:
                raise ZeroDivisionError
            return x**3 - 1
        with pytest.raises(ZeroDivisionError):
            rl.ridder(f, 0.25, 2.0)
        assert len(calls) == 4

    def test_12(self):
        # Huge function values: the radicand overflows to inf, and the run still converges
        _, info = rl.ridder(lambda x: 1e200 * (x - 0.3), 0.0, 1.0, xtol=1e-15, full_output=True)
        assert info.converged and info.root == pytest.approx(0.3, abs = abs_thresh, rel = rel_thresh)
        root, info = rl.ridder(f_cubic, 0.25, 2.0, full_output=True)
        assert root == info.root and info.method == "ridder" and info.flag == "converged"

    def test_13(self):
        # A bracket wider than f64::MAX: the ends are halved before subtracting
        _, info = rl.ridder(lambda x: x, -1e308, 1e308, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (0.0, 1, 3)

#-----------------------------------------------------------------------------#
# ---- ROOT_SCALAR(f, args = None, method = None, bracket = None, fprime = None, fprime2 = None, x0 = None, x1 = None, xtol = None, rtol = None, maxiter = None, options = None)
#-----------------------------------------------------------------------------#
class Testroot_scalar:
    def test_01(self):
        # The method chosen from the arguments when none is named
        assert rl.root_scalar(f_cubic, bracket=[0.0, 3.0]).method == "brentq"
        assert rl.root_scalar(f_cubic, x0=0.2, fprime=f_cubic_prime, fprime2=f_cubic_prime2).method == "halley"
        assert rl.root_scalar(f_cubic, x0=0.2, fprime=f_cubic_prime).method == "newton"
        assert rl.root_scalar(f_cubic, x0=0.2, x1=0.3).method == "secant"
        assert rl.root_scalar(f_cubic, x0=0.2).method == "newton"
        # A bracket wins over a starting point; an empty name means "choose"
        assert rl.root_scalar(f_cubic, bracket=[0.0, 3.0], x0=0.2, method="").method == "brentq"

    def test_02(self):
        # Each bracketing method gives exactly what the standalone function gives
        for name in ("bisect", "brentq", "brenth", "ridder", "toms748"):
            _, direct = getattr(rl, name)(f_quadratic, 0.0, 5.0, args=8, full_output=True)
            assert summary(rl.root_scalar(f_quadratic, args=8, bracket=[0.0, 5.0], method=name)) == summary(direct)
        # Names are case-insensitive, and elements past the second are ignored
        assert rl.root_scalar(f_cubic, bracket=(0.0, 3.0, 99.0), method="BrentQ").method == "brentq"

    def test_03(self):
        # The Newton family gives exactly what newton gives
        _, direct = rl.newton(f_quadratic, 3.0, args=8, x1=3.1, full_output=True)
        assert summary(rl.root_scalar(f_quadratic, args=8, x0=3.0, x1=3.1, method="secant")) == summary(direct)
        _, direct = rl.newton(f_quadratic, 3.0, args=8, fprime=f_quadratic_prime, full_output=True)
        assert summary(rl.root_scalar(f_quadratic, args=8, x0=3.0, fprime=f_quadratic_prime, method="newton")) == summary(direct)
        _, direct = rl.newton(f_quadratic, 3.0, args=8, fprime=f_quadratic_prime, fprime2=f_quadratic_prime2, full_output=True)
        assert summary(rl.root_scalar(f_quadratic, args=8, x0=3.0, fprime=f_quadratic_prime,
                                      fprime2=f_quadratic_prime2, method="halley")) == summary(direct)
        # Arguments a method does not use are ignored
        assert summary(rl.root_scalar(f_quadratic, args=8, x0=3.0, x1=3.1, fprime=f_quadratic_prime,
                                      method="secant")) == summary(rl.root_scalar(f_quadratic, args=8, x0=3.0, x1=3.1))

    def test_04(self):
        # Newton with no derivative estimates one by forward differences: 1 extra call to f per estimate
        info = rl.root_scalar(f_trig, args=(0.5,), x0=1.0, method="newton", xtol=1e-14)
        assert info.converged and info.root == pytest.approx(math.asin(0.5), abs = abs_thresh, rel = rel_thresh)
        calls = []
        rl.root_scalar(lambda x: (calls.append(x), x**3 - 1)[1], x0=0.2, method="newton", maxiter=1)
        h = 1.4901161193847656e-08 * 1.0                       # sqrt(eps) * max(1, |x0|)
        assert calls == [0.2, 0.2 + h]

    def test_05(self):
        # fprime=True: f returns (f, f'), and one Python call serves both
        python_calls = []
        def f(x):
            python_calls.append(x)
            return x**3 - 1, 3 * x**2
        info = rl.root_scalar(f, x0=0.2, fprime=True, method="newton")
        assert info.converged and info.method == "newton"
        assert info.function_calls == len(python_calls) == len(set(python_calls))

    def test_06(self):
        # fprime2=True: f returns (f, f', f''), fprime comes from f whatever was passed, and halley is chosen
        calls = []
        def f(x):
            calls.append(x)
            return f_cubic_and_derivs(x)
        info = rl.root_scalar(f, x0=0.2, fprime=f_cubic_prime, fprime2=True)
        assert info.converged and info.method == "halley"
        assert info.root == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert info.function_calls == len(calls) == len(set(calls))   # one call per point
        with pytest.raises(TypeError, match="sequence of at least 3 numbers"):
            rl.root_scalar(lambda x: (x - 1, 1.0), x0=0.2, fprime2=True)
        with pytest.raises(TypeError, match="sequence of at least 2 numbers"):
            rl.root_scalar(f_cubic, x0=0.2, fprime=True)

    def test_07(self):
        # Options override the explicit arguments; tol is the Newton family's name for xtol
        loose = rl.root_scalar(f_cubic, bracket=[0.0, 3.0], method="bisect", xtol=1e-1)
        tight = rl.root_scalar(f_cubic, bracket=[0.0, 3.0], method="bisect", xtol=1e-1, options={"xtol": 1e-6})
        assert tight.iterations > loose.iterations
        a = rl.root_scalar(f_cubic, x0=0.2, fprime=f_cubic_prime, options={"tol": 1e-3})
        b = rl.root_scalar(f_cubic, x0=0.2, fprime=f_cubic_prime, xtol=1e-3)
        assert summary(a) == summary(b)
        # k reaches toms748
        _, direct = rl.toms748(f_quadratic, 0.0, 5.0, args=8, k=2, full_output=True)
        assert summary(rl.root_scalar(f_quadratic, args=8, bracket=[0.0, 5.0], method="toms748", options={"k": 2})) == summary(direct)
        with pytest.warns(RuntimeWarning, match="above the maximum of 100"):
            rl.root_scalar(f_cubic, bracket=[0.0, 3.0], method="toms748", options={"k": 150})
        with pytest.raises(TypeError, match="unexpected option 'k'"):
            rl.root_scalar(f_cubic, bracket=[0.0, 3.0], method="brentq", options={"k": 2})

    def test_08(self):
        # What each method needs, and names that do not exist
        with pytest.raises(ValueError, match="^Unable to select a solver as neither bracket nor starting point provided.$"):
            rl.root_scalar(f_cubic)
        with pytest.raises(ValueError, match="^Unknown solver foo$"):
            rl.root_scalar(f_cubic, x0=1.0, method="Foo")
        with pytest.raises(ValueError, match="^Bracket needed for bisect$"):
            rl.root_scalar(f_cubic, x0=1.0, method="bisect")
        with pytest.raises(ValueError, match="must hold two numbers"):
            rl.root_scalar(f_cubic, bracket=[0.0], method="bisect")
        with pytest.raises(ValueError, match="^x0 must not be None for newton$"):
            rl.root_scalar(f_cubic, bracket=[0.0, 3.0], method="newton")
        with pytest.raises(ValueError, match="^fprime must be specified for halley$"):
            rl.root_scalar(f_cubic, x0=1.0, method="halley")
        with pytest.raises(ValueError, match="^fprime2 must be specified for halley$"):
            rl.root_scalar(f_cubic, x0=1.0, fprime=f_cubic_prime, method="halley")
        with pytest.raises(ValueError, match="maxiter must be >= 0"):
            rl.root_scalar(f_cubic, bracket=[0.0, 3.0], method="bisect", maxiter=-1)

    def test_09(self):
        # A run that does not converge is reported, not raised
        info = rl.root_scalar(f_cubic, bracket=[0.25, 2.0], method="bisect", maxiter=3)
        assert not info.converged and info.flag == "convergence error" and info.iterations == 3
        info = rl.root_scalar(f_cubic, x0=1.5, method="secant", maxiter=2)
        assert not info.converged

    def test_10(self):
        # NaN is reported too, at the point where f returned it
        info = rl.root_scalar(lambda x: math.nan if x > 1.4 else x - 1.2, bracket=[0.0, 2.0], method="bisect")
        assert (info.converged, info.flag, info.root, info.function_calls) == (False, "value error", 2.0, 2)
        info = rl.root_scalar(lambda x: math.nan if 0.9 < x < 1.1 else x**3 - 1, bracket=[0.0, 2.0], method="toms748")
        assert info.flag == "value error" and 0.9 < info.root < 1.1

    def test_11(self):
        # Errors that are not about convergence still raise
        with pytest.raises(ValueError, match="must have different signs"):
            rl.root_scalar(lambda x: x**2 + 1, bracket=[0.0, 2.0])
        with pytest.raises(ValueError, match="Invalid function value"):
            rl.root_scalar(lambda x: math.inf if x > 1.5 else x - 1, bracket=[0.0, 2.0], method="toms748")
        with pytest.raises(ZeroDivisionError):
            rl.root_scalar(lambda x: 1 / 0, bracket=[0.0, 2.0])
        with pytest.raises(ZeroDivisionError):
            rl.root_scalar(lambda x: (1 / 0, 1.0), x0=0.2, fprime=True)
        with pytest.raises(TypeError):
            rl.root_scalar(f_quadratic, bracket=[0.0, 5.0])     # missing args

    def test_12(self):
        # The result is a RootResults like any other
        info = rl.root_scalar(f_cubic, bracket=[0.0, 3.0])
        assert isinstance(info, rl.RootResults)
        assert info["root"] == info.root == 1.0 and info.converged

    def test_13(self):
        # Secant from a tiny x0 (was: identical f values, immediate failure)
        assert rl.newton(lambda x: x - 1, 1e-20) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

        # Halley must not claim convergence where f*f'' overflows
        _, info = rl.newton(lambda x: math.exp(x) - 2, 460.0, fprime=math.exp, fprime2=math.exp,
                            full_output=True, disp=False)
        assert not info.converged

        # ...nor where f'' is infinite: the correction is dropped, and the Newton step is taken
        _, info = rl.newton(lambda x: x - 1, 0.0, fprime=lambda x: 1.0, fprime2=lambda x: math.inf,
                            full_output=True, disp=False)
        assert info.converged and info.root == 1.0

        # NaN stops Newton at once, as a ValueError
        calls = []
        with pytest.raises(ValueError, match="is NaN"):
            rl.newton(lambda x: (calls.append(x), math.nan)[1], 1.0)
        assert len(calls) == 1                                  # the secant's seeding call

        # Bracketing methods are scale-invariant in f
        for name in ("brentq", "brenth", "ridder"):
            ref = getattr(rl, name)(lambda x: x**3 - 2, 0.0, 2.0, full_output=True)[1]
            for s in (1e-200, 1e200):
                info = getattr(rl, name)(lambda x: s * (x**3 - 2), 0.0, 2.0, full_output=True)[1]
                assert (info.root, info.iterations) == (ref.root, ref.iterations)

        # Ridder never evaluates outside a bracket narrower than the tolerance
        seen = []
        rl.ridder(lambda x: (seen.append(x), x - (1.0 + 2e-14))[1], 1.0, 1.0 + 1e-13)
        assert all(1.0 <= x <= 1.0 + 1e-13 for x in seen)

        # root_scalar's Newton-by-forward-difference reports the calls it makes
        calls = []
        info = rl.root_scalar(lambda x: (calls.append(x), x**3 - 2)[1], x0=1.0, method="newton")
        assert info.function_calls == len(calls)

    def test_14(self):
        # disp and full_output are accepted in options and ignored
        base = rl.root_scalar(f_cubic, bracket=[0.0, 3.0])
        for opts in ({"disp": True}, {"disp": False}, {"full_output": True}):
            assert summary(rl.root_scalar(f_cubic, bracket=[0.0, 3.0], options=opts)) == summary(base)
        # disp=True does not make a failed run raise: root_scalar reports it
        info = rl.root_scalar(f_cubic, bracket=[0.0, 3.0], method="bisect", maxiter=3, options={"disp": True})
        assert not info.converged
        info = rl.root_scalar(f_cubic, x0=0.5, fprime=f_cubic_prime, maxiter=2, options={"disp": True})
        assert not info.converged

    def test_15(self):
        # A complex start searches the complex plane, as newton does, with every method that takes x0
        g, gp, gpp = (lambda z: z**2 + 1), (lambda z: 2 * z), (lambda z: 2.0)
        runs = [
            rl.root_scalar(g, x0=1 + 1j, fprime=gp),
            rl.root_scalar(g, x0=1 + 1j, method="newton"),        # derivative by forward difference
            rl.root_scalar(g, x0=1 + 1j, x1=1 + 2j, method="secant"),
            rl.root_scalar(g, x0=1 + 1j, fprime=gp, fprime2=gpp),
            rl.root_scalar(lambda z: (z**2 + 1, 2 * z), x0=1 + 1j, fprime=True),
            rl.root_scalar(lambda z: (z**2 + 1, 2 * z, 2.0), x0=1 + 1j, fprime2=True),
        ]
        for info in runs:
            assert info.converged and isinstance(info.root, complex)
            assert abs(info.root**2 + 1) < 1e-12
        # Same run as newton from the same start
        _, direct = rl.newton(g, 1 + 1j, fprime=gp, full_output=True)
        assert summary(runs[0]) == summary(direct)
        # A complex x1 moves a real x0 into the complex plane for secant only
        info = rl.root_scalar(g, x0=1.0, x1=2j, method="secant")
        assert info.converged and info.iterations > 0
        assert isinstance(info.root, complex) and abs(info.root**2 + 1) < 1e-12
        info = rl.root_scalar(f_cubic, x0=0.5, x1=1j, fprime=f_cubic_prime)
        assert isinstance(info.root, float)
        # An array start is newton's
        with pytest.raises(ValueError, match="single number"):
            rl.root_scalar(f_cubic, x0=[0.5, 2.0], fprime=f_cubic_prime)
        # x0 is ignored by the bracketing methods
        assert rl.root_scalar(f_cubic, bracket=[0.0, 3.0], x0="unused").root == 1.0

#-----------------------------------------------------------------------------#
# ---- TOMS748(f, a, b, args = None, k = 1, xtol = 2e-12, rtol = 4.0 * EPS, maxiter = 100, full_output = False, disp = True)
#-----------------------------------------------------------------------------#
class Testtoms748:
    def test_01(self):
        # Roots inside the bracket
        assert rl.toms748(f_cubic, 0.25, 2.0, xtol=1e-14) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)
        assert rl.toms748(f_trig, 0.0, 1.5, args=(0.5,), xtol=1e-14) == pytest.approx(math.asin(0.5), abs = abs_thresh, rel = rel_thresh)
        assert rl.toms748(f_cubic, 0.25, 2.0, k=2, xtol=1e-14) == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

    def test_02(self):
        # Every form of args: scalar, tuple, list, several values
        expected = math.sqrt(8)
        assert rl.toms748(f_quadratic, 0.0, 5.0, args=8, xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.toms748(f_quadratic, 0.0, 5.0, args=(8.0,), xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        assert rl.toms748(f_quadratic, 0.0, 5.0, args=[8.0], xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)
        a, b = 5.0, 2.0
        expected = (-b + math.sqrt(b**2 + 4 * a)) / 2
        assert rl.toms748(f_two_args, 0.0, 5.0, args=(a, b), xtol=1e-14) == pytest.approx(expected, abs = abs_thresh, rel = rel_thresh)

    def test_03(self):
        # Exact iteration and call counts; the opening secant step counts as an iteration
        _, info = rl.toms748(f_cubic, 0.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 5, 11)
        _, info = rl.toms748(f_quadratic, 0.0, 5.0, args=8, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.82842712474619, 4, 9)
        _, info = rl.toms748(f_quadratic, 0.0, 5.0, args=8, k=2, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.82842712474619, 4, 12)
        _, info = rl.toms748(lambda x: x**20 - 1, 0.0, 1.5, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (1.0, 7, 16)

    def test_04(self):
        # An end that is an exact root: f(b) is not even evaluated when f(a) == 0
        _, info = rl.toms748(lambda x: x, 0.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (0.0, 0, 1)
        _, info = rl.toms748(lambda x: x - 2.0, 0.0, 2.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (2.0, 0, 2)

    def test_05(self):
        # Input validation, in the order the checks run
        with pytest.raises(ValueError, match=r"^xtol too small \(0 <= 0\)$"):
            rl.toms748(f_cubic, 0.0, 2.0, xtol=0.0)
        with pytest.raises(ValueError, match=r"^rtol too small \(1e-17 < 2.22045e-16\)$"):
            rl.toms748(f_cubic, 0.0, 2.0, rtol=1e-17)
        with pytest.raises(ValueError, match="^maxiter must be greater than 0$"):
            rl.toms748(f_cubic, 0.0, 2.0, maxiter=0)
        with pytest.raises(ValueError, match="^a is not finite inf$"):
            rl.toms748(f_cubic, math.inf, 2.0)
        with pytest.raises(ValueError, match="^b is not finite nan$"):
            rl.toms748(f_cubic, 0.0, math.nan)
        with pytest.raises(ValueError, match=r"^a and b are not an interval \[2.0, 0.0\]$"):
            rl.toms748(f_cubic, 2.0, 0.0)
        with pytest.raises(ValueError, match=r"^a and b are not an interval \[1.5, 1.5\]$"):
            rl.toms748(f_cubic, 1.5, 1.5)
        with pytest.raises(ValueError, match=r"^k too small \(-3 < 1\)$"):
            rl.toms748(f_cubic, 0.0, 2.0, k=-3)
        with pytest.raises(ValueError, match="must have different signs"):
            rl.toms748(lambda x: x**2 + 1, 0.0, 2.0)

    def test_06(self):
        # The smallest rtol accepted is eps, not 4 * eps
        _, info = rl.toms748(f_cubic, 0.0, 2.0, rtol=2.220446049250313e-16, full_output=True)
        assert info.converged

    def test_07(self):
        # k above 100 is lowered, with a warning
        with pytest.warns(RuntimeWarning, match="above the maximum of 100"):
            root = rl.toms748(f_cubic, 0.25, 2.0, k=150)
        assert root == pytest.approx(1.0, abs = abs_thresh, rel = rel_thresh)

    def test_08(self):
        # Budget exhausted: the midpoint of the final bracket is reported
        _, info = rl.toms748(f_cubic, 0.25, 2.0, maxiter=1, full_output=True, disp=False)
        assert (info.root, info.iterations, info.function_calls) == (1.2446822296218651, 2, 6)
        assert not info.converged and info.flag == "convergence error"
        with pytest.raises(RuntimeError):
            rl.toms748(f_cubic, 0.25, 2.0, maxiter=1)

    def test_09(self):
        # NaN is a ValueError naming the point; an infinite value is a ValueError too
        with pytest.raises(ValueError, match=r"^The function value at x=0.25 is NaN; solver cannot continue.$"):
            rl.toms748(lambda x: math.nan if 0.2 < x < 0.3 else x**3 - 1, 0.0, 2.0)
        with pytest.raises(ValueError, match=r"^Invalid function value: f\(2.000000\) -> inf$"):
            rl.toms748(lambda x: math.inf if x > 1.5 else x - 1, 0.0, 2.0)
        with pytest.raises(ValueError, match=r"^Invalid function value: f\(0.000000\) -> -inf$"):
            rl.toms748(lambda x: -math.inf if x < 0.5 else x - 1, 0.0, 2.0)

    def test_10(self):
        # Callback exceptions keep their type, and stop the run at once
        calls = []
        def f(x):
            calls.append(x)
            if len(calls) == 4:
                raise ZeroDivisionError
            return x**3 - 1
        with pytest.raises(ZeroDivisionError):
            rl.toms748(f, 0.25, 2.0)
        assert len(calls) == 4
        with pytest.raises(TypeError):
            rl.toms748(f_quadratic, 0.0, 5.0)  # missing args

    def test_11(self):
        # With k = 2, every interpolation step proposes a fresh point: none is evaluated twice
        points = []
        def f(x):
            points.append(x)
            return x**3 - 2
        _, info = rl.toms748(f, -1.0, 3.0, k=2, full_output=True)
        assert info.converged and len(points) == len(set(points)) == info.function_calls == 14

    def test_12(self):
        # Roots far below zero, and the result fields
        _, info = rl.toms748(lambda x: math.sin(x / 1000) - 0.3, -3500.0, -2000.0, full_output=True)
        assert (info.root, info.iterations, info.function_calls) == (-3446.2853076051906, 4, 9)
        root, info = rl.toms748(f_cubic, 0.25, 2.0, full_output=True)
        assert root == info.root and info.method == "toms748" and info.flag == "converged"

    def test_13(self):
        # Inverse cubic steps are used whatever the scale of f
        ref = rl.toms748(lambda x: x**20 - 1, 0.0, 1.5, full_output=True)[1]
        for s in (1e-200, 1e200):
            info = rl.toms748(lambda x: s * (x**20 - 1), 0.0, 1.5, full_output=True)[1]
            assert (info.iterations, info.function_calls) == (ref.iterations, ref.function_calls)

    def test_14(self):
        # Ends near f64::MAX: the midpoint does not overflow into f(inf)
        assert rl.toms748(lambda x: x - 1.5e308, 1e308, 1.7e308) == pytest.approx(1.5e308, abs = abs_thresh, rel = rel_thresh)

#-----------------------------------------------------------------------------#
# ---- ROOTRESULTS
#-----------------------------------------------------------------------------#
class TestRootResults:
    KEYS = ["converged", "flag", "function_calls", "iterations", "method", "root"]

    def test_01(self):
        # Dict-style access agrees with attribute access, field by field
        _, info = rl.newton(f_cubic, 1.5, full_output=True)
        for key in self.KEYS:
            assert info[key] == getattr(info, key)
            assert type(info[key]) is type(getattr(info, key))

    def test_02(self):
        # keys() lists every field, in the order repr prints them
        _, info = rl.newton(f_cubic, 1.5, full_output=True)
        assert info.keys() == self.KEYS
        printed = [line.split(":")[0].strip() for line in repr(info).splitlines()]
        assert printed == self.KEYS

    def test_03(self):
        # Membership, and an unknown key raises KeyError
        _, info = rl.newton(f_cubic, 1.5, full_output=True)
        assert "root" in info
        assert "x" not in info
        with pytest.raises(KeyError):
            info["x"]

    def test_04(self):
        # repr renders values the way Python would
        _, info = rl.newton(f_cubic, 1.5, maxiter=2, full_output=True, disp=False)
        text = repr(info)
        assert "converged: False" in text
        assert f"root: {info.root!r}" in text
        _, info = rl.newton(lambda x: x - 1.0, 0.5, fprime=lambda x: 1.0, full_output=True)
        assert "root: 1.0" in repr(info)
        _, info = rl.newton(lambda x: x - 1e-300, 2e-300, fprime=lambda x: 1.0, full_output=True)
        assert repr(info).splitlines()[-1] == "          root: 1e-300"  # not a run of zeros

    def test_05(self):
        # Frozen: fields cannot be reassigned
        _, info = rl.newton(f_cubic, 1.5, full_output=True)
        with pytest.raises(AttributeError):
            info.root = 0.0
