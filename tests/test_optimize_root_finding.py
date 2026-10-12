#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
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
# ---- NEWTON(func, x0, fprime = None, args = None, tol = 1e-12, maxiter = 100, fprime2 = None, x1 = None, rtol = 4.0 * EPS, full_output = false, disp = True)
#-----------------------------------------------------------------------------#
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

class Testnewton:
    def test_01(self):
        # Secant Method
        assert rl.newton(f_cubic, 1.5) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_cubic, 1.5, fprime=f_cubic_prime) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

        # Halley's Method
        assert rl.newton(f_cubic, 1.5, fprime=f_cubic_prime, fprime2=f_cubic_prime2) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        # Secant Method
        assert rl.newton(f_quadratic, 3.0, args=8) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=8) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

        # Halley's Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, fprime2=f_quadratic_prime2, args=8) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        # Secant Method
        assert rl.newton(f_quadratic, 3.0, args=(8.0,)) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=(8.0,)) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

        # Halley's Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, fprime2=f_quadratic_prime2, args=(8.0,)) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        # Secant Method
        assert rl.newton(f_quadratic, 3.0, args=[8.0]) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=[8.0]) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

        # Halley's Method
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, fprime2=f_quadratic_prime2, args=[8.0]) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        # x^2 + 2x - 8 = 0  →  positive root = 2.0
        a, b     = 8.0, 2.0
        expected = (-b + math.sqrt(b**2 + 4 * a)) / 2.0

        # Secant Method
        assert rl.newton(f_two_args, 3.0, args=(a, b)) == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_two_args, 3.0, fprime=f_two_args_prime, args=(a, b)) == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

        # Halley's Method
        assert rl.newton(f_two_args, 3.0, fprime=f_two_args_prime, fprime2=f_two_args_prime2, args=(a, b)) == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        a        = 0.5
        expected = math.asin(a)

        # Secant Method
        assert rl.newton(f_trig, 1.0, args=(a,)) == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(f_trig, 1.0, fprime=f_trig_prime, args=(a,)) == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

        # Halley's Method
        assert rl.newton(f_trig, 1.0, fprime=f_trig_prime, fprime2=f_trig_prime2, args=(a,)) == pytest.approx(expected, abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        assert rl.newton(f_cubic, 1.5, tol=1e-6, rtol=1e-6) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)
        assert rl.newton(f_quadratic, 3.0, fprime=f_quadratic_prime, args=(8.0,), tol=1e-6, rtol=1e-6) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        assert rl.newton(f_cubic, 1.5, x1=2.0) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)
        assert rl.newton(f_quadratic, 3.0, x1=4.0, args=(8.0,)) == pytest.approx(math.sqrt(8), abs=abs_thresh, rel=rel_thresh)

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
        assert rl.newton(lambda x: x**3 - 1, 1.5) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

        # Newton-Raphson Method
        assert rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

        # Halley's Method
        assert rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x) == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        # full_output defaults to False — the return stays a bare float
        assert isinstance(rl.newton(f_cubic, 1.5), float)
        assert isinstance(rl.newton(f_cubic, 1.5, fprime=f_cubic_prime), float)

    def test_14(self):
        # Converged run, one per method
        root, info = rl.newton(f_cubic, 1.5, full_output=True)
        assert root == pytest.approx(1.0, abs=abs_thresh, rel=rel_thresh)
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
        # Zero derivative: x^2 has f'(0) = 0, so Newton cannot step
        _, info = rl.newton(lambda x: x**2, 0.0, fprime=lambda x: 2 * x,
            full_output=True, disp=False)
        assert info.converged is False
        assert info.flag == "convergence error"
        assert info.iterations == 1
        assert info.method == "newton"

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
