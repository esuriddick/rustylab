#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import math
import warnings
import pytest
import numpy as np
from scipy import integrate as sp
from scipy.optimize import brentq
from rustylab import integrate as rl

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
def approx(expected, rel = rel_thresh, abs_ = abs_thresh):
    return pytest.approx(expected, rel = rel, abs = abs_)

def bratu(x, y):
    return np.vstack((y[1], -np.exp(y[0])))

def bratu_bc(ya, yb):
    return np.array([ya[0], yb[0]])

def bratu_exact(x):
    # The lower solution of y'' + exp(y) = 0, y(0) = y(1) = 0:
    # y = -2 log(cosh(θ(x - 1/2)/2) / cosh(θ/4)), θ = sqrt(2) cosh(θ/4)
    theta = brentq(lambda t: t - math.sqrt(2) * math.cosh(t / 4), 0, 4, xtol=1e-15)
    return -2 * np.log(np.cosh(theta * (x - 0.5) / 2) / math.cosh(theta / 4))

def eig(x, y, p):
    return np.vstack((y[1], -p[0]**2 * y[0]))

def eig_bc(ya, yb, p):
    return np.array([ya[0], yb[0], ya[1] - p[0]])

def eig_guess():
    y = np.zeros((2, 5))
    y[0, 1], y[0, 3] = 1.0, -1.0
    return np.linspace(0, 1, 5), y

def lobatto_rms(sol, fun, x):
    """The RMS relative residual of `sol` on each interval of `x`, by the three
    interior nodes of the 5-point Lobatto rule (the residual vanishes at the
    end nodes)."""
    out = []
    for a, b in zip(x[:-1], x[1:]):
        pts = (a + b) / 2 + np.array([-1, 0, 1]) * (b - a) / 2 * math.sqrt(3 / 7)
        f = fun(pts, sol(pts))
        r = np.abs((sol(pts, 1) - f) / (1 + np.abs(f)))**2
        out.append(math.sqrt(49 / 180 * np.sum(r[:, [0, 2]]) + 16 / 45 * np.sum(r[:, 1])))
    return np.array(out)

#-----------------------------------------------------------------------------#
# ---- SOLVE_BVP(fun, bc, x, y, p = None, S = None, fun_jac = None, bc_jac = None, tol = 0.001, max_nodes = 1000, verbose = 0, bc_tol = None)
#-----------------------------------------------------------------------------#
class Testsolve_bvp:
    def test_01(self):
        # A cubic solution is in the collocation space: y'' = 6x, y(0) = 0,
        # y(1) = 1 is solved exactly on the first mesh, slopes included
        res = rl.solve_bvp(lambda x, y: np.vstack((y[1], 6 * x)),
                           lambda ya, yb: np.array([ya[0], yb[0] - 1]),
                           np.linspace(0, 1, 4), np.zeros((2, 4)))
        assert res.status == 0 and res.success and res.niter == 1 and res.x.size == 4
        xx = np.linspace(-0.5, 1.5, 21)
        assert res.sol(xx)[0] == approx(xx**3)
        assert res.sol(xx)[1] == approx(3 * xx**2)
        assert res.yp[0] == approx(3 * res.x**2)

    @pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-9])
    def test_02(self, tol):
        # Bratu's lower solution: the same meshes as SciPy, the same values to
        # rounding, and an error a small multiple of the residual tolerance
        x, y = np.linspace(0, 1, 5), np.zeros((2, 5))
        mine = rl.solve_bvp(bratu, bratu_bc, x, y, tol=tol)
        ref = sp.solve_bvp(bratu, bratu_bc, x, y, tol=tol)
        assert mine.status == ref.status == 0
        assert mine.x.size == ref.x.size and mine.niter == ref.niter
        assert mine.x == approx(ref.x)
        assert mine.y == approx(ref.y)
        xx = np.linspace(0, 1, 101)
        assert np.max(np.abs(mine.sol(xx)[0] - bratu_exact(xx))) < 10 * tol

    def test_03(self):
        # Bratu's upper solution, from a guess near it
        y = np.vstack((np.full(5, 3.0), np.zeros(5)))
        mine = rl.solve_bvp(bratu, bratu_bc, np.linspace(0, 1, 5), y)
        ref = sp.solve_bvp(bratu, bratu_bc, np.linspace(0, 1, 5), y)
        assert mine.status == 0 and mine.x.size == ref.x.size
        assert mine.sol(0.5)[0] == approx(ref.sol(0.5)[0])

    def test_04(self):
        # rms_residuals is the 5-point Lobatto estimate of each interval's RMS
        # relative residual, and yp is the right-hand side at the nodes
        res = rl.solve_bvp(bratu, bratu_bc, np.linspace(0, 1, 5), np.zeros((2, 5)), tol=1e-5)
        assert res.rms_residuals.shape == (res.x.size - 1,)
        assert res.rms_residuals == approx(lobatto_rms(res.sol, bratu, res.x))
        assert np.all(res.rms_residuals < 1e-5)
        assert res.yp == approx(bratu(res.x, res.y))

    def test_05(self):
        # An unknown parameter: the eigenvalue 2π of y'' + k²y = 0
        x, y = eig_guess()
        res = rl.solve_bvp(eig, eig_bc, x, y, p=[6.0], tol=1e-8)
        ref = sp.solve_bvp(eig, eig_bc, x, y, p=[6.0], tol=1e-8)
        assert res.p.shape == (1,)
        assert abs(res.p[0] - 2 * math.pi) < 1e-8
        assert res.x.size == ref.x.size
        xx = np.linspace(0, 1, 11)
        assert np.max(np.abs(res.sol(xx)[0] - np.sin(2 * math.pi * xx))) < 1e-6

    def test_06(self):
        # Analytic Jacobians give the finite-difference answer, as SciPy does
        def fj(x, y, p):
            dy = np.zeros((2, 2, x.size))
            dy[0, 1], dy[1, 0] = 1.0, -p[0]**2
            dp = np.zeros((2, 1, x.size))
            dp[1, 0] = -2 * p[0] * y[0]
            return dy, dp
        def bj(ya, yb, p):
            return (np.array([[1.0, 0], [0, 0], [0, 1]]), np.array([[0.0, 0], [1, 0], [0, 0]]),
                    np.array([[0.0], [0], [-1]]))
        x, y = eig_guess()
        a = rl.solve_bvp(eig, eig_bc, x, y, p=[6.0], fun_jac=fj, bc_jac=bj, tol=1e-6)
        b = rl.solve_bvp(eig, eig_bc, x, y, p=[6.0], tol=1e-6)
        ref = sp.solve_bvp(eig, eig_bc, x, y, p=[6.0], fun_jac=fj, bc_jac=bj, tol=1e-6)
        assert a.x.size == b.x.size == ref.x.size
        assert a.p[0] == approx(b.p[0])

    def test_07(self):
        # Without parameters, fun_jac may return df_dy alone or in a tuple
        jac = lambda x, y: np.stack((np.stack((0 * x, 1 + 0 * x)), np.stack((-np.exp(y[0]), 0 * x))))
        x, y = np.linspace(0, 1, 5), np.zeros((2, 5))
        a = rl.solve_bvp(bratu, bratu_bc, x, y, fun_jac=jac, tol=1e-6)
        b = rl.solve_bvp(bratu, bratu_bc, x, y, fun_jac=lambda x, y: (jac(x, y),), tol=1e-6)
        assert a.status == b.status == 0
        assert a.y == approx(b.y)

    @pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-7])
    def test_08(self, tol):
        # A singular term: Emden's equation y'' + 2y'/x + y⁵ = 0, y'(0) = 0,
        # y(1) = sqrt(3/4), solved by (1 + x²/3)^(-1/2). Newton stops short
        # on the first mesh at tol=1e-6, and the mesh must still be SciPy's
        S = np.array([[0.0, 0], [0, -2]])
        f = lambda x, y: np.vstack((y[1], -y[0]**5))
        bc = lambda ya, yb: np.array([ya[1], yb[0] - math.sqrt(0.75)])
        x, y = np.linspace(0, 1, 5), np.vstack((np.ones(5), np.zeros(5)))
        res = rl.solve_bvp(f, bc, x, y, S=S, tol=tol)
        ref = sp.solve_bvp(f, bc, x, y, S=S, tol=tol)
        assert res.status == ref.status == 0
        assert res.niter == ref.niter and res.x == approx(ref.x)
        xx = np.linspace(0, 1, 101)
        assert res.sol(xx) == approx(ref.sol(xx))
        assert np.max(np.abs(res.sol(xx)[0] - (1 + xx**2 / 3)**-0.5)) < 0.1 * tol
        assert res.y[1, 0] == 0.0

    def test_09(self):
        # Conditions tying both ends: the periodic solution sin(x) of
        # y'' + 2y = sin(x), with the mesh SciPy reaches
        f = lambda x, y: np.vstack((y[1], -2 * y[0] + np.sin(x)))
        bc = lambda ya, yb: ya - yb
        x, y = np.linspace(0, 2 * math.pi, 9), np.zeros((2, 9))
        res = rl.solve_bvp(f, bc, x, y, tol=1e-8)
        ref = sp.solve_bvp(f, bc, x, y, tol=1e-8)
        assert res.status == 0 and res.x.size == ref.x.size
        xx = np.linspace(0, 2 * math.pi, 50)
        assert np.max(np.abs(res.sol(xx)[0] - np.sin(xx))) < 1e-9

    def test_10(self):
        # The complex domain: y'' = -(1+i)y, y(0) = 1, y(1) = 0
        w = np.sqrt(1 + 1j)
        res = rl.solve_bvp(lambda x, y: np.vstack((y[1], -(1 + 1j) * y[0])),
                           lambda ya, yb: np.array([ya[0] - 1, yb[0]]),
                           np.linspace(0, 1, 5), np.zeros((2, 5), complex), tol=1e-8)
        assert res.status == 0 and res.y.dtype == complex and res.sol.c.dtype == complex
        xx = np.linspace(0, 1, 41)
        assert np.max(np.abs(res.sol(xx)[0] - np.sin(w * (1 - xx)) / np.sin(w))) < 1e-9

    def test_11(self):
        # A boundary layer of width 1e-3: SciPy's mesh, and the exact solution
        e = 1e-3
        x, y = np.linspace(0, 1, 11), np.zeros((2, 11))
        f = lambda x, y: np.vstack((y[1], -y[1] / e))
        res = rl.solve_bvp(f, lambda ya, yb: np.array([ya[0], yb[0] - 1]), x, y, tol=1e-6, max_nodes=10**5)
        ref = sp.solve_bvp(f, lambda ya, yb: np.array([ya[0], yb[0] - 1]), x, y, tol=1e-6, max_nodes=10**5)
        assert res.status == 0 and res.x.size == ref.x.size and res.niter == ref.niter
        xx = np.linspace(0, 1, 2001)
        exact = -np.expm1(-xx / e) / -np.expm1(-1 / e)
        assert np.max(np.abs(res.sol(xx)[0] - exact)) < 1e-8

    @pytest.mark.parametrize("mixed", [False, True])
    def test_12(self, mixed):
        # A larger linear system, with separated and with mixed conditions
        n = 12
        A = np.random.default_rng(3).standard_normal((n, n)) / math.sqrt(n)
        f = lambda x, y: A @ y + np.cos(x)
        if mixed:
            bc = lambda ya, yb: np.concatenate((ya[:n // 2] - yb[:n // 2], yb[n // 2:] - 1))
        else:
            bc = lambda ya, yb: np.concatenate((ya[:n // 2], yb[n // 2:] - 1))
        x, y = np.linspace(0, 3, 30), np.zeros((n, 30))
        res = rl.solve_bvp(f, bc, x, y, tol=1e-8, max_nodes=10**5)
        ref = sp.solve_bvp(f, bc, x, y, tol=1e-8, max_nodes=10**5)
        assert res.status == ref.status == 0 and res.x.size == ref.x.size
        assert res.sol(1.7) == approx(ref.sol(1.7))

    def test_13(self):
        # Too many nodes needed: the mesh before the refinement that would
        # exceed max_nodes comes back, as SciPy's does
        x, y = np.linspace(0, 1, 5), np.vstack((np.full(5, 3.0), np.zeros(5)))
        res = rl.solve_bvp(bratu, bratu_bc, x, y, max_nodes=6)
        ref = sp.solve_bvp(bratu, bratu_bc, x, y, max_nodes=6)
        assert res.status == ref.status == 1 and not res.success
        assert res.x.size == ref.x.size == 5 and res.niter == ref.niter == 1
        assert res.message == "The maximum number of mesh nodes was exceeded."

    def test_14(self):
        # A singular collocation system: two copies of one condition
        res = rl.solve_bvp(lambda x, y: np.vstack((y[1], -y[0])), lambda ya, yb: np.array([ya[0], ya[0]]),
                           np.linspace(0, 1, 5), np.ones((2, 5)))
        assert res.status == 2 and res.niter == 1 and not res.success
        assert res.y == approx(np.ones((2, 5)))

    def test_15(self):
        # Boundary residuals that cannot reach bc_tol
        res = rl.solve_bvp(bratu, lambda ya, yb: np.array([ya[0]**3, yb[0]]),
                           np.linspace(0, 1, 5), np.ones((2, 5)), bc_tol=1e-30)
        assert res.status == 3 and not res.success and res.niter == 10
        assert "bc_tol" in res.message
        # rms_residuals describe the solution returned, not an earlier iterate
        assert res.rms_residuals == approx(lobatto_rms(res.sol, bratu, res.x), rel=default_rel_thresh)

    def test_16(self, capsys):
        # verbose=1 reports the outcome; verbose=2 a line per iteration too
        x, y = np.linspace(0, 1, 5), np.zeros((2, 5))
        rl.solve_bvp(bratu, bratu_bc, x, y, verbose=0)
        assert capsys.readouterr().out == ""
        rl.solve_bvp(bratu, bratu_bc, x, y, verbose=1)
        out = capsys.readouterr().out.splitlines()
        assert out[0] == "The solver converged to the requested tolerance." and len(out) == 2
        rl.solve_bvp(bratu, bratu_bc, x, y, verbose=2, tol=1e-6)
        out = capsys.readouterr().out.splitlines()
        assert out[0].split()[0] == "Iteration" and len(out) == 1 + 4 + 2
        # The table is SciPy's, cell for cell
        sp.solve_bvp(bratu, bratu_bc, x, y, verbose=2, tol=1e-6)
        ref = capsys.readouterr().out.splitlines()
        assert [r.split() for r in out[:5]] == [r.split() for r in ref[:5]]
        # One row per iteration, the last one included, when bc_tol is not met;
        # every row is measured, as SciPy's are, even when only bc_tol fails
        res = rl.solve_bvp(bratu, lambda ya, yb: np.array([ya[0]**3, yb[0]]),
                           x, np.ones((2, 5)), bc_tol=1e-30, verbose=2)
        out = capsys.readouterr().out.splitlines()
        assert res.status == 3 and len(out) == 1 + res.niter + 2
        assert all(np.isfinite(float(r.split()[1])) for r in out[1:1 + res.niter])

    def test_17(self):
        # p is passed only when given, and an empty p still is
        seen = []
        def f(x, y, *p):
            seen.append(len(p))
            return np.vstack((y[1], -y[0]))
        bc = lambda ya, yb, *p: np.array([ya[0], yb[0] - 1])
        rl.solve_bvp(f, bc, np.linspace(0, 1, 3), np.zeros((2, 3)))
        assert set(seen) == {0}
        seen.clear()
        res = rl.solve_bvp(f, bc, np.linspace(0, 1, 3), np.zeros((2, 3)), p=[])
        assert set(seen) == {1} and res.p.shape == (0,)
        assert rl.solve_bvp(f, bc, np.linspace(0, 1, 3), np.zeros((2, 3))).p is None

    def test_18(self):
        # Bad input is refused
        f, bc = lambda x, y: np.vstack((y[1], -y[0])), lambda ya, yb: np.array([ya[0], yb[0]])
        x, y = np.linspace(0, 1, 4), np.zeros((2, 4))
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, [0.0, 1.0, 1.0, 2.0], y)
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, [0.0], np.zeros((2, 1)))
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, x, np.zeros((2, 3)))
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, x, np.zeros(4))
        with pytest.raises(ValueError):
            rl.solve_bvp(lambda x, y: y[0], bc, x, y)
        with pytest.raises(ValueError):
            rl.solve_bvp(lambda x, y, p: f(x, y), lambda ya, yb, p: ya, x, y, p=[1.0])
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, x, y, S=np.eye(3))
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, x, y, S=np.eye(2))
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, x, y, verbose=3)
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, x, y, tol=-1.0)
        with pytest.raises(ValueError):
            rl.solve_bvp(f, bc, x, np.full((2, 4), np.nan))
        # fun fails where the residual is checked: SciPy leaves that interval
        # unrefined and reports success with a NaN in rms_residuals
        hole = lambda x, y: np.where(np.abs(x - 0.3) < 0.02, np.nan, bratu(x, y))
        with pytest.raises(ValueError, match="where the residual is checked"):
            rl.solve_bvp(hole, bratu_bc, np.linspace(0, 1, 5), np.zeros((2, 5)), tol=1e-6)
        # fun fails only at a midpoint the first refinement creates
        notch = lambda x, y: np.where(np.abs(x - 0.0625) < 1e-3, np.nan, bratu(x, y))
        with pytest.raises(ValueError, match="not finite on the mesh of 9 nodes"):
            rl.solve_bvp(notch, bratu_bc, np.linspace(0, 1, 5), np.zeros((2, 5)), tol=1e-5)
        with pytest.raises(TypeError):
            rl.solve_bvp(f, bc, x, y, p=[1j])
        with pytest.raises(TypeError):
            rl.solve_bvp(lambda x, y: 1j * y, bc, x, y)
        with pytest.raises(TypeError):
            rl.solve_bvp(None, bc, x, y)

    def test_19(self):
        # A tolerance below 100 eps is raised to it, with a warning; an
        # exception in a callback reaches the caller as it was raised
        with pytest.warns(RuntimeWarning):
            rl.solve_bvp(lambda x, y: np.vstack((y[1], 6 * x)), lambda ya, yb: np.array([ya[0], yb[0] - 1]),
                         np.linspace(0, 1, 4), np.zeros((2, 4)), tol=1e-20)
        def boom(x, y):
            raise ZeroDivisionError("inside fun")
        with pytest.raises(ZeroDivisionError, match="inside fun"):
            rl.solve_bvp(boom, bratu_bc, np.linspace(0, 1, 4), np.zeros((2, 4)))

#-----------------------------------------------------------------------------#
# ---- BVPSOLUTION AND BVPRESULT
#-----------------------------------------------------------------------------#
class TestBvpSolution:
    def setup_method(self):
        self.res = rl.solve_bvp(lambda x, y: np.vstack((y[1], 6 * x)), lambda ya, yb: np.array([ya[0], yb[0] - 1]),
                                np.linspace(0, 1, 4), np.zeros((2, 4)))

    def test_01(self):
        # PPoly's layout: c is (order, intervals, n), highest power first
        sol = self.res.sol
        assert sol.c.shape == (4, 3, 2) and sol.x.tolist() == self.res.x.tolist()
        assert sol.c[:, 0, 0] == approx([1.0, 0.0, 0.0, 0.0])
        assert sol(0.5).shape == (2,) and sol([0.1, 0.2, 0.3]).shape == (2, 3)

    def test_02(self):
        # Derivatives: by nu, or as another solution
        sol = self.res.sol
        xx = np.linspace(0, 1, 9)
        assert sol(xx, 1)[0] == approx(3 * xx**2)
        assert sol(xx, 2)[0] == approx(6 * xx)
        assert sol(xx, 3)[0] == approx(np.full(9, 6.0))
        assert sol(xx, 4)[0] == approx(np.zeros(9))
        d = sol.derivative()
        assert d.c.shape == (3, 3, 2) and d(xx)[0] == approx(3 * xx**2)
        assert sol.derivative(5)(0.5)[0] == 0.0

    def test_03(self):
        # Outside the mesh: extrapolated, or NaN
        sol = self.res.sol
        assert sol.extrapolate is True
        assert sol(2.0)[0] == approx(8.0)
        assert np.isnan(sol(2.0, extrapolate=False)).all()
        assert sol(1.0, extrapolate=False)[0] == approx(1.0)
        with pytest.raises(ValueError):
            sol(0.5, -1)
        with pytest.raises(ValueError):
            sol(np.zeros((2, 2)))

class TestBvpResult:
    def test_01(self):
        res = rl.solve_bvp(bratu, bratu_bc, np.linspace(0, 1, 5), np.zeros((2, 5)))
        assert res.keys() == ["message", "success", "status", "sol", "p", "x", "y", "yp", "rms_residuals", "niter"]
        assert res["x"] is not None and "rms_residuals" in res and "t" not in res
        assert res["status"] == res.status == 0 and res.p is None
        assert repr(res).splitlines()[0].strip().startswith("message:")
        with pytest.raises(KeyError):
            res["t"]
        with pytest.raises(AttributeError):
            res.t
