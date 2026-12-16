#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import sys
import math
import warnings
import pytest
import numpy as np
import scipy.sparse as sparse
from scipy import integrate as sp
from rustylab import integrate as rl

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6
METHODS = ("RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA")
EXPLICIT = ("RK23", "RK45", "DOP853")

# Robertson's problem at t = 40 and van der Pol's (mu = 1000) at t = 2000,
# where Radau at rtol 1e-13/1e-12 here and in SciPy agree to 13 digits
ROBERTSON_40 = [0.7158270687194035, 9.185534764557752e-06, 0.28416374574583]
VDP_2000 = [1.7061677321704776, -0.0008928097010248018]

#-----------------------------------------------------------------------------#
# ---- HELPERS
#-----------------------------------------------------------------------------#
def approx(expected, rel = rel_thresh, abs_ = abs_thresh):
    return pytest.approx(expected, rel = rel, abs = abs_)

def oscillator(t, y):
    return [y[1], -y[0]]

def lotka(t, y):
    return [1.5 * y[0] - y[0] * y[1], -3 * y[1] + y[0] * y[1]]

def robertson(t, y):
    return [-0.04 * y[0] + 1e4 * y[1] * y[2],
            0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1]**2,
            3e7 * y[1]**2]

def vdp(t, y):
    return [y[1], 1000 * (1 - y[0]**2) * y[1] - y[0]]

def within(y, exact, rtol, atol, factor):
    """The global error stays within `factor` local tolerances: what a
    solver run at (rtol, atol) promises, up to the error's accumulation."""
    y, exact = np.asarray(y), np.asarray(exact)
    return bool(np.all(np.abs(y - exact) <= factor * (atol + rtol * np.abs(exact))))

class Euler(rl.OdeSolver):
    """A solver written in Python: fixed-step explicit Euler."""
    def __init__(self, fun, t0, y0, t_bound, vectorized, h=0.01, **extraneous):
        super().__init__(fun, t0, y0, t_bound, vectorized)
        self.h = h

    def _step_impl(self):
        h = min(self.h, abs(self.t_bound - self.t)) * self.direction
        self.y_prev = self.y
        self.y = self.y + h * self.fun(self.t, self.y)
        self.t = self.t + h
        return True, None

    def _dense_output_impl(self):
        return Linear(self.t_old, self.t, self.y_prev, self.y)

class Linear(rl.DenseOutput):
    def __init__(self, t_old, t, y_old, y):
        super().__init__(t_old, t)
        self.y_old, self.y = y_old, y

    def _call_impl(self, t):
        w = (t - self.t_old) / (self.t - self.t_old)
        return np.add.outer(self.y_old, 0 * w) + np.multiply.outer(self.y - self.y_old, w)

class Const(rl.DenseOutput):
    def __init__(self, t_old, t, value):
        super().__init__(t_old, t)
        self.value = value

    def _call_impl(self, t):
        return np.full((1,) + np.shape(t), float(self.value))

#-----------------------------------------------------------------------------#
# ---- SOLVE_IVP(fun, t_span, y0, method = 'RK45', t_eval = None, dense_output = False, events = None, vectorized = False, args = None, **options)
#-----------------------------------------------------------------------------#
class Testsolve_ivp:
    @pytest.mark.parametrize("method, degree", [
        ("RK23", 2), ("RK45", 4), ("DOP853", 7), ("Radau", 4), ("BDF", 0), ("LSODA", 0),
    ])
    def test_01(self, method, degree):
        # y' = f(t) with f a polynomial of the degree the method's quadrature is
        # exact for: every step is exact, so the end value is, to rounding
        c = np.arange(1.0, degree + 2)
        f = lambda t, y: [sum(ck * t**k for k, ck in enumerate(c))]
        exact = sum(ck * 3.0**(k + 1) / (k + 1) for k, ck in enumerate(c))
        res = rl.solve_ivp(f, (0, 3), [0.0], method=method)
        assert res.success and res.status == 0
        assert res.y[0, -1] == approx(exact)

    @pytest.mark.parametrize("method, degree", [("RK23", 3), ("RK45", 4), ("DOP853", 7), ("Radau", 3)])
    def test_02(self, method, degree):
        # The dense output is exact for solutions of its degree: Hermite cubic
        # (RK23), quartic (RK45), order 7 (DOP853), collocation cubic (Radau)
        f = lambda t, y: [degree * t**(degree - 1) + 1]
        res = rl.solve_ivp(f, (0, 2), [0.0], method=method, dense_output=True, first_step=0.3)
        tt = np.linspace(0, 2, 37)
        assert res.sol(tt)[0] == approx(tt**degree + tt)

    @pytest.mark.parametrize("method", EXPLICIT)
    def test_03(self, method):
        # The explicit pairs and their controller are SciPy's to the step: same
        # number of steps and evaluations, and the same solution to rounding
        for rtol in (1e-6, 1e-8):
            mine = rl.solve_ivp(lotka, (0, 15), [10, 5], method=method, rtol=rtol, atol=rtol * 1e-3)
            ref = sp.solve_ivp(lotka, (0, 15), [10, 5], method=method, rtol=rtol, atol=rtol * 1e-3)
            assert mine.nfev == ref.nfev and mine.t.size == ref.t.size
            assert mine.y[:, -1] == approx(ref.y[:, -1])

    @pytest.mark.parametrize("method", EXPLICIT)
    def test_04(self, method):
        # One step from the same state: SciPy's interpolant, to rounding
        f = lambda t, y: [math.cos(3 * t) * y[1] + y[0]**2, -y[0]]
        a = getattr(rl, method)(f, 0.0, [0.3, 1.0], 10.0, first_step=0.4)
        b = getattr(sp, method)(f, 0.0, [0.3, 1.0], 10.0, first_step=0.4)
        a.step()
        b.step()
        tt = np.linspace(a.t_old, a.t, 7)
        assert a.dense_output()(tt) == approx(b.dense_output()(tt))

    @pytest.mark.parametrize("method", METHODS)
    def test_05(self, method):
        # The harmonic oscillator over two periods, against sin/cos; the error
        # is measured against the amplitude, 1, since each component passes
        # through zero
        rtol, atol = 1e-8, 1e-10
        res = rl.solve_ivp(oscillator, (0, 4 * math.pi), [0.0, 1.0], method=method, rtol=rtol, atol=atol)
        t = res.t[-1]
        assert t == 4 * math.pi
        err = np.abs(res.y[:, -1] - [math.sin(t), math.cos(t)])
        assert np.all(err <= 100 * (atol + rtol))

    @pytest.mark.parametrize("method", ("Radau", "BDF", "LSODA"))
    def test_06(self, method):
        # Robertson's stiff chemistry, against a reference to 13 digits
        rtol, atol = 1e-7, 1e-12
        res = rl.solve_ivp(robertson, (0, 40), [1.0, 0.0, 0.0], method=method, rtol=rtol, atol=atol)
        assert res.success and res.njev > 0 and res.nlu > 0
        assert within(res.y[:, -1], ROBERTSON_40, rtol, atol, 100)
        assert res.y[:, -1].sum() == approx(1.0)

    @pytest.mark.parametrize("method", ("Radau", "BDF", "LSODA"))
    def test_07(self, method):
        # Van der Pol at mu = 1000: stiff with fast transitions, in a few
        # thousand evaluations where an explicit method would need millions
        rtol, atol = 1e-6, 1e-9
        res = rl.solve_ivp(vdp, (0, 2000), [2.0, 0.0], method=method, rtol=rtol, atol=atol)
        assert res.success and res.nfev < 20000
        assert within(res.y[:, -1], VDP_2000, rtol, atol, 1000)

    def test_08(self):
        # LSODA stays with Adams on a nonstiff problem and switches to BDF on a
        # stiff one (BDF needs Jacobians)
        res = rl.solve_ivp(lotka, (0, 15), [10, 5], method="LSODA", rtol=1e-6)
        assert res.njev == 0 and res.nlu == 0
        res = rl.solve_ivp(vdp, (0, 2000), [2.0, 0.0], method="LSODA", rtol=1e-6)
        assert res.njev > 0 and res.nlu > 0

    @pytest.mark.parametrize("method", METHODS)
    def test_09(self, method):
        # The complex domain, every method: y' = iy
        rtol, atol = 1e-9, 1e-12
        res = rl.solve_ivp(lambda t, y: 1j * y, (0, 2), [1.0 + 0j], method=method, rtol=rtol, atol=atol)
        assert res.y.dtype == np.complex128
        assert abs(res.y[0, -1] - np.exp(2j)) <= 100 * (atol + rtol)

    def test_10(self):
        # t_eval: exactly those times, forwards and backwards
        te = np.linspace(0, 10, 11)
        res = rl.solve_ivp(oscillator, (0, 10), [0.0, 1.0], t_eval=te, rtol=1e-10, atol=1e-12)
        assert np.array_equal(res.t, te) and res.y.shape == (2, 11)
        assert within(res.y[0], np.sin(te), 1e-10, 1e-12, 1000)
        res = rl.solve_ivp(oscillator, (10, 0), [math.sin(10), math.cos(10)], t_eval=[10, 5, 0], rtol=1e-10, atol=1e-12)
        assert res.t.tolist() == [10, 5, 0]
        assert within(res.y[0], np.sin([10, 5, 0]), 1e-10, 1e-12, 1000)

    def test_11(self):
        # Without t_eval: every step, from t0
        res = rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0])
        assert res.t[0] == 0 and res.t[-1] == 1 and np.all(np.diff(res.t) > 0)
        assert res.y[:, 0].tolist() == [0.0, 1.0]

    def test_12(self):
        # A falling ball: quadratic, so RK45 and its interpolant are exact, and
        # the terminal event lands on sqrt(2h/g) to rounding
        def ground(t, y):
            return y[0]
        ground.terminal = True
        ground.direction = -1
        res = rl.solve_ivp(lambda t, y: [y[1], -9.81], (0, 10), [10.0, 0.0], events=ground, dense_output=True)
        t_hit = math.sqrt(2 * 10.0 / 9.81)
        assert res.status == 1 and res.success
        assert res.t_events[0] == approx([t_hit])
        assert res.y_events[0].shape == (1, 2)
        assert res.y_events[0][0] == approx(np.array([0.0, -9.81 * t_hit]), abs_=1e-12)
        assert res.t[-1] == res.t_events[0][0] and res.sol.t_max == res.t[-1]

    def test_13(self):
        # Several events: a zero at t0 counts, directions filter, and the
        # results come one array per event, y_events shaped (k, n)
        def up(t, y):
            return y[0] - 0.5
        up.direction = 1
        res = rl.solve_ivp(oscillator, (0, 10), [0.0, 1.0], events=[lambda t, y: y[0], up], rtol=1e-13, atol=1e-15)
        assert res.t_events[0] == approx([0.0, math.pi, 2 * math.pi, 3 * math.pi])
        assert res.t_events[1] == approx([math.pi / 6, 2 * math.pi + math.pi / 6])
        assert [y.shape for y in res.y_events] == [(4, 2), (2, 2)]
        ref = sp.solve_ivp(oscillator, (0, 10), [0.0, 1.0], events=[lambda t, y: y[0], up], rtol=1e-13, atol=1e-15)
        for mine, theirs in zip(res.t_events, ref.t_events):
            assert mine == approx(theirs)

    def test_14(self):
        # terminal = k: stop at the k-th occurrence, and t_eval stops there too
        def zero(t, y):
            return y[0]
        zero.terminal = 3
        res = rl.solve_ivp(oscillator, (0, 20), [0.0, 1.0], events=zero, t_eval=np.linspace(0, 20, 41))
        assert res.status == 1 and len(res.t_events[0]) == 3
        assert res.t[-1] <= res.t_events[0][-1]
        ref = sp.solve_ivp(oscillator, (0, 20), [0.0, 1.0], events=zero, t_eval=np.linspace(0, 20, 41))
        assert res.t_events[0] == approx(ref.t_events[0])
        assert np.array_equal(res.t, ref.t)

    def test_15(self):
        # No events: None; an empty list: empty lists
        res = rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0])
        assert res.t_events is None and res.y_events is None
        res = rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0], events=[])
        assert res.t_events == [] and res.y_events == []

    def test_16(self):
        # args reach fun, jac and the events
        seen = set()
        def f(t, y, k):
            seen.add("fun")
            return [-k * y[0]]
        def jac(t, y, k):
            seen.add("jac")
            return [[-k]]
        def ev(t, y, k):
            seen.add("event")
            return y[0] - 0.5
        res = rl.solve_ivp(f, (0, 1), [1.0], method="Radau", jac=jac, events=ev, args=(2.0,), rtol=1e-13, atol=1e-16)
        assert seen == {"fun", "jac", "event"}
        assert res.t_events[0] == approx([math.log(2) / 2])
        with pytest.raises(TypeError):
            rl.solve_ivp(f, (0, 1), [1.0], args=2.0)

    @pytest.mark.parametrize("method", METHODS)
    def test_17(self, method):
        # vectorized: fun gets (n, k) arrays, with the same result
        calls = []
        def f(t, y):
            calls.append(np.shape(y))
            return -np.arange(1, 4)[:, None] * y
        res = rl.solve_ivp(f, (0, 1), [1.0, 1.0, 1.0], method=method, vectorized=True, rtol=1e-8, atol=1e-10)
        assert all(len(s) == 2 and s[0] == 3 for s in calls)
        assert within(res.y[:, -1], np.exp(-np.arange(1, 4)), 1e-8, 1e-10, 100)

    def test_18(self):
        # The vectorized finite-difference Jacobian is one call for all columns
        f = lambda t, y: -np.arange(1, 6)[:, None] * y if np.ndim(y) == 2 else -np.arange(1, 6) * y
        a = rl.solve_ivp(f, (0, 1), np.ones(5), method="Radau", vectorized=True)
        b = rl.solve_ivp(f, (0, 1), np.ones(5), method="Radau")
        assert a.nfev < b.nfev and a.njev == b.njev

    @pytest.mark.parametrize("method", ("Radau", "BDF", "LSODA"))
    def test_19(self, method):
        # The Jacobian as a function, a matrix, or a sparse matrix
        J = np.array([[0.0, 1.0], [-1.0, 0.0]])
        for jac in (lambda t, y: J, J, sparse.csr_matrix(J)):
            res = rl.solve_ivp(oscillator, (0, 5), [0.0, 1.0], method=method, jac=jac, rtol=1e-8, atol=1e-10)
            assert res.success
            assert within(res.y[:, -1], [math.sin(5), math.cos(5)], 1e-8, 1e-10, 100)

    @pytest.mark.parametrize("method", ("Radau", "BDF"))
    def test_20(self, method):
        # jac_sparsity: a diagonal Jacobian takes one evaluation per estimate
        f = lambda t, y: -np.arange(1, 9) * y
        dense = rl.solve_ivp(f, (0, 1), np.ones(8), method=method)
        sparse_ = rl.solve_ivp(f, (0, 1), np.ones(8), method=method, jac_sparsity=np.eye(8))
        assert sparse_.nfev < dense.nfev
        assert within(sparse_.y[:, -1], np.exp(-np.arange(1, 9)), 1e-3, 1e-6, 100)

    def test_21(self):
        # LSODA's band: a diagonal system with lband = uband = 0
        f = lambda t, y: -np.arange(1, 9) * y
        dense = rl.solve_ivp(f, (0, 30), np.ones(8), method="LSODA")
        band = rl.solve_ivp(f, (0, 30), np.ones(8), method="LSODA", lband=0, uband=0)
        assert band.njev == dense.njev and band.nfev <= dense.nfev

    def test_22(self):
        # dense_output: an OdeSolution through every step, extrapolating outside
        res = rl.solve_ivp(oscillator, (0, 3), [0.0, 1.0], dense_output=True, rtol=1e-10, atol=1e-12)
        sol = res.sol
        assert (sol.t_min, sol.t_max) == (0.0, 3.0)
        assert sol(res.t)[:, -1] == approx(res.y[:, -1])
        assert sol(1.0).shape == (2,) and sol([1.0, 2.0]).shape == (2, 2)
        assert within(sol(np.linspace(0, 3, 50))[0], np.sin(np.linspace(0, 3, 50)), 1e-10, 1e-12, 1000)
        assert rl.solve_ivp(oscillator, (0, 3), [0.0, 1.0]).sol is None

    def test_23(self):
        # Edge cases: an empty interval and an empty system
        res = rl.solve_ivp(oscillator, (1, 1), [0.0, 1.0], dense_output=True)
        assert res.status == 0 and res.t.tolist() == [1.0, 1.0]
        assert res.sol(1.0) == approx([0.0, 1.0])
        res = rl.solve_ivp(lambda t, y: y, (0, 1), np.zeros(0))
        assert res.status == 0 and res.y.shape == (0, 2)

    def test_24(self):
        # A solver written in Python, through solve_ivp: steps, events and
        # dense output go through its methods
        res = rl.solve_ivp(lambda t, y, k: -k * y, (0, 1), [1.0], method=Euler, args=(1.0,),
                           dense_output=True, events=lambda t, y, k: y[0] - 0.5)
        assert res.status == 0 and res.nfev == 100
        assert res.y[0, -1] == approx(0.99**100)
        assert len(res.t_events[0]) == 1 and res.sol(0.005)[0] == approx(0.995)

    def test_25(self):
        # Exceptions raised by fun or an event reach the caller as raised
        with pytest.raises(ZeroDivisionError):
            rl.solve_ivp(lambda t, y: 1 / 0, (0, 1), [1.0])
        with pytest.raises(ZeroDivisionError):
            rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0], events=lambda t, y: 1 / 0)

    @pytest.mark.parametrize("kwargs, error", [
        (dict(method="RK99"), ValueError),
        (dict(method=dict), ValueError),
        (dict(t_eval=[2.0]), ValueError),
        (dict(t_eval=[0.5, 0.2]), ValueError),
        (dict(atol=-1.0), ValueError),
        (dict(rtol=[1e-3, 1e-3, 1e-3]), ValueError),
        (dict(max_step=0.0), ValueError),
        (dict(first_step=2.0), ValueError),
        (dict(first_step=-0.1), ValueError),
    ])
    def test_26(self, kwargs, error):
        # Bad arguments are refused
        with pytest.raises(error):
            rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0], **kwargs)

    def test_27(self):
        # Shapes: y0 must be 1-D, fun must return n values, t_span a pair
        with pytest.raises(ValueError):
            rl.solve_ivp(oscillator, (0, 1), [[0.0, 1.0]])
        with pytest.raises(ValueError):
            rl.solve_ivp(lambda t, y: [1, 2, 3], (0, 1), [0.0, 1.0])
        with pytest.raises(ValueError):
            rl.solve_ivp(oscillator, (0, 1, 2), [0.0, 1.0])
        with pytest.raises(TypeError):
            rl.solve_ivp(lambda t, y: [1j, 0], (0, 1), [0.0, 1.0])

    def test_28(self):
        # Warnings: options the method ignores, and an rtol below 100 eps
        with pytest.warns(RuntimeWarning, match="no effect"):
            rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0], foo=3)
        with pytest.warns(RuntimeWarning, match="rtol"):
            rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0], rtol=1e-20)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0], method="LSODA", min_step=1e-12, lband=1, uband=1)

    def test_29(self):
        # A step that cannot be taken ends the run with status -1: y' = y²
        # blows up at t = 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = rl.solve_ivp(lambda t, y: [y[0] * y[0]], (0, 2), [1.0], method="RK45")
            ref = sp.solve_ivp(lambda t, y: [y[0] * y[0]], (0, 2), [1.0], method="RK45")
        assert res.status == -1 and not res.success and res.message
        assert ref.status == -1 and res.t[-1] == approx(ref.t[-1], rel=1e-9)

    def test_30(self, monkeypatch):
        # Without NumPy, arrays come back as nested lists
        monkeypatch.setitem(sys.modules, "numpy", None)
        res = rl.solve_ivp(lambda t, y: [-y[0]], (0, 1), [1.0], t_eval=[0.0, 1.0], rtol=1e-8, atol=1e-10)
        assert isinstance(res.y, list) and isinstance(res.t, list)
        assert within(res.y[0][1], math.exp(-1), 1e-8, 1e-10, 100)

    @pytest.mark.parametrize("method", ("Radau", "BDF"))
    def test_31(self, method):
        # A sparse Jacobian stays sparse, in any format, and gives the dense
        # one's solution: the heat equation on 60 points
        n = 60
        A = sparse.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr") * (n + 1) ** 2
        f = lambda t, y: A @ y + math.sin(t)
        y0 = np.sin(np.pi * np.linspace(0, 1, n + 2)[1:-1])
        kw = dict(method=method, rtol=rel_thresh, atol=abs_thresh)
        dense = rl.solve_ivp(f, (0, 0.1), y0, jac=A.toarray(), **kw)
        ref = sp.solve_ivp(f, (0, 0.1), y0, jac=A, **kw)
        for jac in (A, A.tocsc(), sparse.coo_array(A), lambda t, y: A, lambda t, y: A.tocsc()):
            res = rl.solve_ivp(f, (0, 0.1), y0, jac=jac, **kw)
            assert res.success and res.nlu == dense.nlu
            assert np.allclose(res.y[:, -1], dense.y[:, -1], rtol=rel_thresh, atol=abs_thresh)
            assert within(res.y[:, -1], ref.y[:, -1], rel_thresh, abs_thresh, 100)

    @pytest.mark.parametrize("method", ("Radau", "BDF"))
    def test_32(self, method):
        # Stiff oscillators y'' = -w²y: with h·w large the iteration matrix's
        # diagonal is small next to its off-diagonal, so the sparse LU must
        # pivot off the diagonal
        w, k = 1e4, 6
        J = sparse.block_diag([sparse.csr_array([[0.0, w], [-w, 0.0]])] * k, format="csr")
        y0 = np.tile([0.0, 1.0], k)
        t = 1e-3
        res = rl.solve_ivp(lambda t, y: J @ y, (0, t), y0, method=method, jac=J, rtol=rel_thresh, atol=abs_thresh)
        dense = rl.solve_ivp(lambda t, y: J @ y, (0, t), y0, method=method, jac=J.toarray(), rtol=rel_thresh, atol=abs_thresh)
        assert res.success and res.nlu == dense.nlu
        assert within(res.y[:, -1], np.tile([math.sin(w * t), math.cos(w * t)], k), rel_thresh, abs_thresh, 1000)
        assert np.allclose(res.y[:, -1], dense.y[:, -1], rtol=rel_thresh, atol=abs_thresh)

    @pytest.mark.parametrize("method", ("Radau", "BDF"))
    def test_33(self, method):
        # Complex states with a sparse Jacobian; and a pattern with no
        # diagonal, which the iteration matrices add
        n = 30
        B = sparse.diags([np.ones(n - 1), -np.ones(n - 1)], [-1, 1], format="csr") * 5.0
        Jc = (B - 50j * sparse.eye(n)).tocsr()
        g = lambda t, y: B @ y - 50j * y
        y0 = np.exp(1j * np.arange(n))
        kw = dict(method=method, rtol=1e-8, atol=1e-10)
        a = rl.solve_ivp(g, (0, 1), y0, jac=Jc, **kw)
        b = rl.solve_ivp(g, (0, 1), y0, jac=Jc.toarray(), **kw)
        assert a.success and np.allclose(a.y[:, -1], b.y[:, -1], rtol=rel_thresh, atol=abs_thresh)
        a = rl.solve_ivp(lambda t, y: B @ y, (0, 1), np.ones(n), jac=B, **kw)
        b = rl.solve_ivp(lambda t, y: B @ y, (0, 1), np.ones(n), jac=B.toarray(), **kw)
        assert a.success and np.allclose(a.y[:, -1], b.y[:, -1], rtol=rel_thresh, atol=abs_thresh)

    @pytest.mark.parametrize("method", ("Radau", "BDF"))
    def test_34(self, method):
        # A sparse jac_sparsity is read by its stored nonzeros: an explicit
        # zero is no entry. On a 2D grid, the sparse estimate agrees with SciPy
        f8 = lambda t, y: -np.arange(1, 9) * y
        P = sparse.csr_matrix(np.eye(8)) + sparse.csr_matrix(([0.0], ([0], [7])), shape=(8, 8))
        a = rl.solve_ivp(f8, (0, 1), np.ones(8), method=method, jac_sparsity=P)
        b = rl.solve_ivp(f8, (0, 1), np.ones(8), method=method, jac_sparsity=np.eye(8))
        assert a.nfev == b.nfev and np.array_equal(a.y, b.y)
        m = 12
        T = sparse.diags([np.ones(m - 1), -2 * np.ones(m), np.ones(m - 1)], [-1, 0, 1])
        L = (sparse.kron(sparse.eye(m), T) + sparse.kron(T, sparse.eye(m))).tocsr() * (m + 1) ** 2
        f = lambda t, y: L @ y - y ** 3
        y0 = np.random.default_rng(0).random(m * m)
        res = rl.solve_ivp(f, (0, 0.5), y0, method=method, jac_sparsity=L, rtol=rel_thresh, atol=abs_thresh)
        ref = sp.solve_ivp(f, (0, 0.5), y0, method=method, jac_sparsity=L, rtol=rel_thresh, atol=abs_thresh)
        full = rl.solve_ivp(f, (0, 0.5), y0, method=method, rtol=rel_thresh, atol=abs_thresh)
        assert res.success and res.nfev < full.nfev
        assert within(res.y[:, -1], ref.y[:, -1], rel_thresh, abs_thresh, 100)

    @pytest.mark.parametrize("method", ("Radau", "BDF"))
    def test_35(self, method):
        # A sparse jac or jac_sparsity of the wrong shape is refused
        f8 = lambda t, y: -np.arange(1, 9) * y
        for key in ("jac", "jac_sparsity"):
            with pytest.raises(ValueError, match=r"shape \(8, 8\)"):
                rl.solve_ivp(f8, (0, 1), np.ones(8), method=method, **{key: sparse.eye(3, format="csr")})
        with pytest.raises(ValueError, match=r"shape \(8, 8\)"):
            rl.solve_ivp(f8, (0, 1), np.ones(8), method=method, jac=lambda t, y: sparse.eye(5, format="csr"))

    @pytest.mark.parametrize("method", ("Radau", "BDF"))
    def test_36(self, method):
        # A sparse-like `jac` with a negative coordinate, or fewer values than
        # coordinates, is refused rather than misread
        class Coo:
            def __init__(self, row, col, data):
                self.shape = (2, 2)
                self.row, self.col, self.data = np.array(row), np.array(col), np.array(data)

            def tocoo(self):
                return self

        f = lambda t, y: -y
        with pytest.raises(ValueError, match="outside its shape"):
            rl.solve_ivp(f, (0, 1), np.ones(2), method=method, jac=Coo([0, -1], [0, 1], [-1.0, -1.0]))
        with pytest.raises(ValueError, match="as many values as coordinates"):
            rl.solve_ivp(f, (0, 1), np.ones(2), method=method, jac=Coo([0, 1], [0, 1], [-1.0]))
        with pytest.raises(ValueError, match="as many values as coordinates"):
            rl.solve_ivp(f, (0, 1), np.ones(2), method=method, jac_sparsity=Coo([0, 1], [0, 1], [1.0]))
        # A sparse Jacobian that is mostly full is factored as the dense one is
        J = -np.eye(6) - 0.1 * np.ones((6, 6))
        g = lambda t, y: J @ y
        a = rl.solve_ivp(g, (0, 1), np.ones(6), method=method, jac=sparse.csr_array(J))
        b = rl.solve_ivp(g, (0, 1), np.ones(6), method=method, jac=J)
        assert a.nlu == b.nlu and np.array_equal(a.y, b.y)

#-----------------------------------------------------------------------------#
# ---- ODERESULT
#-----------------------------------------------------------------------------#
class TestOdeResult:
    def test_01(self):
        res = rl.solve_ivp(oscillator, (0, 1), [0.0, 1.0])
        keys = ['message', 'success', 'status', 't', 'y', 'sol', 't_events', 'y_events', 'nfev', 'njev', 'nlu']
        assert res.keys() == keys
        assert all(k in res for k in keys) and "x" not in res
        assert res["nfev"] == res.nfev and res["success"] is True
        with pytest.raises(KeyError):
            res["x"]
        with pytest.raises(AttributeError):
            res.x
        assert "message: " in repr(res)

#-----------------------------------------------------------------------------#
# ---- SOLVER CLASSES
#-----------------------------------------------------------------------------#
class TestOdeSolver:
    @pytest.mark.parametrize("method", METHODS)
    def test_01(self, method):
        # Manual stepping: status, t_old, step_size and the dense output
        s = getattr(rl, method)(oscillator, 0.0, [0.0, 1.0], 1.0)
        assert (s.status, s.t, s.t_old, s.step_size, s.n, s.direction) == ("running", 0.0, None, None, 2, 1.0)
        with pytest.raises(RuntimeError):
            s.dense_output()
        while s.status == "running":
            t = s.t
            assert s.step() is None
            assert s.t_old == t and s.step_size == approx(s.t - t)
            d = s.dense_output()
            assert (d.t_old, d.t) == (s.t_old, s.t)
            assert d(s.t) == approx(s.y, abs_=1e-14)
        assert s.status == "finished" and s.t == 1.0 and s.nfev > 0
        with pytest.raises(RuntimeError):
            s.step()

    def test_02(self):
        # A built-in solver's state is read-only
        s = rl.RK45(oscillator, 0.0, [0.0, 1.0], 1.0)
        for name, value in (("t", 1.0), ("y", [1.0, 2.0]), ("status", "finished"), ("nfev", 1)):
            with pytest.raises(AttributeError):
                setattr(s, name, value)
        assert isinstance(s, rl.OdeSolver)

    def test_03(self):
        # Backwards, to t_bound exactly
        s = rl.DOP853(oscillator, 1.0, [math.sin(1), math.cos(1)], -1.0, rtol=1e-10, atol=1e-12)
        while s.status == "running":
            s.step()
        assert s.t == -1.0 and s.direction == -1.0
        assert within(s.y, [math.sin(-1), math.cos(-1)], 1e-10, 1e-12, 100)

    def test_04(self):
        # fun counts in nfev; fun_single and fun_vectorized do not
        s = rl.RK45(oscillator, 0.0, [0.0, 1.0], 1.0)
        n = s.nfev
        assert s.fun(0.0, np.array([1.0, 2.0])) == approx([2.0, -1.0])
        assert s.nfev == n + 1
        assert s.fun_vectorized(0.0, np.array([[1.0, 3.0], [2.0, 4.0]])) == approx(np.array([[2.0, 4.0], [-1.0, -3.0]]))
        assert s.fun_single(0.0, np.array([1.0, 2.0])) == approx([2.0, -1.0]) and s.nfev == n + 1

    def test_05(self):
        # A Python subclass: the base does the bookkeeping, complex is refused
        s = Euler(lambda t, y: -y, 0.0, [1.0], 0.05, False)
        assert s.status == "running" and s.n == 1
        while s.status == "running":
            assert s.step() is None
        assert s.t == approx(0.05) and s.nfev == 5 and s.y[0] == approx(0.99**5)
        assert s.dense_output()(s.t_old)[0] == approx(0.99**4)
        with pytest.raises(ValueError):
            Euler(lambda t, y: -y, 0.0, [1j], 1.0, False)

    def test_06(self):
        # Ignored options warn; complex states and a complex fun on a real
        # problem
        with pytest.warns(RuntimeWarning):
            rl.RK23(oscillator, 0.0, [0.0, 1.0], 1.0, jac=None)
        s = rl.Radau(lambda t, y: 1j * y, 0.0, [1.0 + 0j], 1.0)
        s.step()
        assert isinstance(complex(s.y[0]), complex)
        with pytest.raises(TypeError):
            rl.RK45(lambda t, y: [1j], 0.0, [0.0], 1.0)

#-----------------------------------------------------------------------------#
# ---- DENSEOUTPUT AND ODESOLUTION
#-----------------------------------------------------------------------------#
class TestOdeSolution:
    def test_01(self):
        # At a shared time, the segment ending there; alt_segment, the one starting
        segs = [Const(0.0, 1.0, 1.0), Const(1.0, 2.0, 2.0)]
        assert rl.OdeSolution([0.0, 1.0, 2.0], segs)(1.0)[0] == 1.0
        assert rl.OdeSolution([0.0, 1.0, 2.0], segs, alt_segment=True)(1.0)[0] == 2.0
        sol = rl.OdeSolution([0.0, 1.0, 2.0], segs)
        assert sol([-1.0, 0.5, 1.5, 3.0]).tolist() == [[1.0, 1.0, 2.0, 2.0]]
        assert (sol.t_min, sol.t_max) == (0.0, 2.0)

    def test_02(self):
        # Decreasing breakpoints
        segs = [Const(2.0, 1.0, 1.0), Const(1.0, 0.0, 2.0)]
        sol = rl.OdeSolution([2.0, 1.0, 0.0], segs)
        assert sol(1.0)[0] == 1.0 and sol(0.5)[0] == 2.0 and sol(1.5)[0] == 1.0
        assert rl.OdeSolution([2.0, 1.0, 0.0], segs, alt_segment=True)(1.0)[0] == 2.0
        assert (sol.t_min, sol.t_max) == (0.0, 2.0)

    def test_03(self):
        # Bad breakpoints are refused
        with pytest.raises(ValueError):
            rl.OdeSolution([0.0, 2.0, 1.0], [Const(0, 1, 0), Const(1, 2, 0)])
        with pytest.raises(ValueError):
            rl.OdeSolution([0.0, 1.0], [Const(0, 1, 0), Const(1, 2, 0)])

    def test_04(self):
        # DenseOutput: t_min/t_max, and t must be at most 1-D
        d = Const(2.0, 1.0, 3.0)
        assert (d.t_min, d.t_max) == (1.0, 2.0)
        assert d(1.5).shape == (1,) and d([1.2, 1.4]).shape == (1, 2)
        with pytest.raises(ValueError):
            d(np.zeros((2, 2)))
