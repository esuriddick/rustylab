#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
from rustylab import optimize as rl
import math
import sys
import copy
import warnings
import numpy as np
import inspect
from scipy import optimize as sc
import scipy.optimize._linesearch as sc_linesearch

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
default_abs_thresh = 1e-12
default_rel_thresh = 1e-6
# Where the solver stops, not rounding, decides how close two answers can be:
# BFGS, CG, Newton-CG and the unbounded L-BFGS-B leave SciPy's path in the last
# bits (BLAS), and from there each meets `gtol` at a slightly different point.
solver_abs_thresh = 1e-8
solver_rel_thresh = 1e-4
# SciPy's default `gtol` for BFGS, CG and L-BFGS-B: what the answer is held to.
scipy_gtol = 1e-5

#-----------------------------------------------------------------------------#
# ---- MINIMIZE(fun, x0, args = None, method = None, jac = None, hess = None, hessp = None, bounds = None, constraints = None, tol = None, callback = None, options = None)
#-----------------------------------------------------------------------------#
NM = "Nelder-Mead"
def quadratic(x):
    """Sum of squares, minimum 0 at the origin."""
    return float(x @ x)

def beale(x):
    return ((1.5 - x[0] + x[0]*x[1])**2 + (2.25 - x[0] + x[0]*x[1]**2)**2
            + (2.625 - x[0] + x[0]*x[1]**3)**2)

def assert_matches_scipy(fun, x0, **kwargs):
    """Every reported field must match SciPy's: the two run the same algorithm,
    so the counts are equal and the values agree to the last bits."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = sc.minimize(fun, x0, method=NM, **kwargs)
        got = rl.minimize(fun, x0, method=NM, **kwargs)
    assert np.asarray(got.x) == pytest.approx(want.x, abs=abs_thresh, rel=rel_thresh)
    assert got.fun == pytest.approx(want.fun, abs=abs_thresh, rel=rel_thresh)
    assert (want.nit, want.nfev) == (got.nit, got.nfev)
    assert (want.status, want.success, want.message) == (got.status, got.success, got.message)
    assert np.asarray(got.final_simplex[0]) == pytest.approx(want.final_simplex[0], abs=abs_thresh, rel=rel_thresh)
    assert np.asarray(got.final_simplex[1]) == pytest.approx(want.final_simplex[1], abs=abs_thresh, rel=rel_thresh)
    return got

class Testminimize:
    @pytest.mark.parametrize("fun, x0", [
        (sc.rosen, [1.3, 0.7, 0.8]),
        (sc.rosen, [-1.2, 1.0, 0.5, -0.3, 2.0]),
        (sc.rosen, [0.4]),
        (sc.rosen, [0.0, 0.0, 0.0]),
        (quadratic, [3.0, -4.0]),
        (beale, [1.0, 1.0]),
        (lambda x: 1.0, [1.0, 2.0]),
        (lambda x: float(np.abs(x).sum()), [1.5, -2.5]),
    ])
    def test_01(self, fun, x0):
        # Nelder-Mead matches SciPy
        assert_matches_scipy(fun, x0)

    @pytest.mark.parametrize("options", [
        {"adaptive": True},
        {"xatol": 1e-8, "fatol": 1e-10},
        {"maxiter": 7},
        {"maxfev": 25},
        {"maxfev": 3},
        {"maxfev": 2},
        {"maxiter": 50, "maxfev": 60},
        {"return_all": True},
        {"initial_simplex": np.array([[1.0, 0.5], [1.2, 0.4], [0.9, 0.8]])},
    ])
    def test_02(self, options):
        # Options match SciPy
        assert_matches_scipy(sc.rosen, [1.3, 0.7], options=options)

    @pytest.mark.parametrize("bounds", [
        [(0.0, 0.5), (0.0, 0.5)],
        [(0.0, None), (None, 0.9)],
        [(0.3, 0.3), (0.0, 1.0)],
        [(0.0, 1.0), (0.0, 1.0)],
    ])
    def test_03(self, bounds):
        # Bounds match SciPy
        got = assert_matches_scipy(sc.rosen, [0.4, 0.4], bounds=bounds)
        lo = [b[0] if b[0] is not None else -math.inf for b in bounds]
        hi = [b[1] if b[1] is not None else math.inf for b in bounds]
        assert all(l <= v <= h for v, l, h in zip(got.x, lo, hi))

    def test_04(self):
        # `tol` sets both tolerances
        assert_matches_scipy(sc.rosen, [1.3, 0.7], tol=1e-9)

    def test_05(self):
        # `args` are passed through
        assert_matches_scipy(lambda x, a, b: a * quadratic(x) + b, [2.0, 1.0], args=(3.0, 1.0))
        assert_matches_scipy(lambda x, a: a * quadratic(x), [2.0, 1.0], args=3.0)

    def test_06(self):
        # `x0` outside bounds is clipped with a warning
        with pytest.warns(rl.OptimizeWarning, match="not within the specified bounds"):
            res = rl.minimize(sc.rosen, [5.0, -5.0], method=NM, bounds=[(0.0, 0.5), (0.0, 0.5)])
        assert all(0.0 <= v <= 0.5 for v in res.x)

    def test_07(self):
        # Callback sees every iteration
        seen_sp, seen_rl = [], []
        sc.minimize(sc.rosen, [1.3, 0.7], method=NM, callback=lambda xk: seen_sp.append(np.copy(xk)))
        rl.minimize(sc.rosen, [1.3, 0.7], method=NM, callback=lambda xk: seen_rl.append(np.copy(xk)))
        assert len(seen_rl) == len(seen_sp)
        assert all(b == pytest.approx(a, abs=abs_thresh, rel=rel_thresh) for a, b in zip(seen_sp, seen_rl))

    def test_08(self):
        # Callback `StopIteration` halts with status 99
        def stopper(intermediate_result):
            assert set(intermediate_result.keys()) == {"x", "fun"}
            if intermediate_result.fun < 1.0:
                raise StopIteration
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=NM, callback=stopper)
        assert (res.status, res.success) == (99, False)
        assert res.message == "`callback` raised `StopIteration`."

    def test_09(self):
        # Callback exception propagates unchanged
        def boom(xk):
            raise KeyError("no such key")
        with pytest.raises(KeyError):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NM, callback=boom)

    def test_10(self):
        # Objective exception keeps its type
        with pytest.raises(ZeroDivisionError):
            rl.minimize(lambda x: 1 / 0, [1.0, 2.0], method=NM)

    def test_11(self):
        # Rejects a non-scalar objective
        with pytest.raises(ValueError, match="must return a scalar"):
            rl.minimize(lambda x: np.array([1.0, 2.0]), [1.0, 2.0], method=NM)

    @pytest.mark.parametrize("kwargs, exc, match", [
        ({"method": "nope"}, ValueError, "Unknown solver"),
        ({"method": "SLSQP"}, NotImplementedError, "not implemented yet"),
        ({"method": NM, "bounds": [(1.0, 0.0), (0.0, 1.0)]}, ValueError, "upper bound is less"),
        ({"method": NM, "bounds": [(0.0, 1.0)] * 3}, ValueError, "not compatible"),
        ({"method": NM, "options": {"initial_simplex": np.zeros((2, 2))}}, ValueError, r"\(N\+1,N\)"),
        ({"method": NM, "constraints": [{"type": "eq", "fun": lambda x: x[0]}]},
         NotImplementedError, "Constrained"),
    ])
    def test_12(self, kwargs, exc, match):
        # Input errors
        with pytest.raises(exc, match=match):
            rl.minimize(sc.rosen, [1.0, 2.0], **kwargs)

    def test_13(self):
        # Defaults to BFGS
        res = rl.minimize(sc.rosen, [1.3, 0.7], jac=sc.rosen_der)
        assert np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)
        assert "hess_inv" in res

    def test_14(self):
        # Rejects a two-dimensional `x0`
        with pytest.raises(ValueError, match="one dimension"):
            rl.minimize(sc.rosen, [[1.0, 2.0]], method=NM)

    def test_15(self):
        # Warns about unknown options
        with pytest.warns(rl.OptimizeWarning, match="Unknown solver options: bogus"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NM, options={"bogus": 1})

    @pytest.mark.parametrize("kwargs, match", [
        ({"jac": lambda x: x}, "does not use gradient information"),
        ({"hess": lambda x: x}, "does not use Hessian information"),
        ({"hessp": lambda x, p: p}, "does not use Hessian-vector product"),
    ])
    def test_16(self, kwargs, match):
        # Warns about unusable derivatives
        with pytest.warns(RuntimeWarning, match=match):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NM, **kwargs)

    def test_17(self):
        # Result `repr` matches SciPy
        want = sc.minimize(sc.rosen, [1.3, 0.7], method=NM)
        got = rl.minimize(sc.rosen, [1.3, 0.7], method=NM)
        assert repr(got) == repr(want)

    def test_18(self):
        # Result supports attribute and item access
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=NM)
        assert res["x"][0] == res.x[0]
        assert "nfev" in res and "jac" not in res
        with pytest.raises(AttributeError):
            _ = res.jac

    def test_19(self):
        # `return_all` records each iteration
        want = sc.minimize(sc.rosen, [1.3, 0.7], method=NM, options={"return_all": True})
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=NM, options={"return_all": True})
        assert all(np.asarray(b) == pytest.approx(a, abs=abs_thresh, rel=rel_thresh) for a, b in zip(want.allvecs, res.allvecs))
        assert len(res.allvecs) == res.nit
        assert np.array_equal(res.allvecs[-1], np.asarray(res.x))

#-----------------------------------------------------------------------------#
# ---- MINIMIZE: GRADIENT METHODS (BFGS, CG)
#-----------------------------------------------------------------------------#
GRAD_METHODS = ["BFGS", "CG"]
def quad_der(x):
    return 2 * np.asarray(x, dtype=float)

def himmelblau(x):
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2

def _zoom_with_width_fix():
    """SciPy's `_zoom` with the one deviation rustylab makes on purpose: its
    interpolation safeguards measure distances with `abs(dalpha)`, where SciPy
    uses the signed `dalpha` and so accepts trial steps outside the bracket
    whenever `a_hi < a_lo`. `None` once SciPy's source no longer has the slip,
    in which case the stock function is already the right reference."""
    src = inspect.getsource(sc_linesearch._zoom)
    old = ("cchk = delta1 * dalpha", "qchk = delta2 * dalpha")
    if not all(o in src for o in old):
        return None
    for o in old:
        src = src.replace(o, o.replace("dalpha", "abs(dalpha)"))
    ns = dict(vars(sc_linesearch))
    exec(src, ns)
    return ns["_zoom"]

SC_ZOOM_FIXED = _zoom_with_width_fix()

def assert_agrees_with_scipy(method, fun, x0, jac=None, **kwargs):
    """Agreement, not bit-equality.

    SciPy's BFGS and CG reach `np.dot` for their matrix-vector products, so
    their iterates depend on the BLAS the machine happens to have; the same
    SciPy gives different last bits on different builds. What must hold is that
    both find the same minimum, agree on why they stopped, and that ours is not
    the worse answer.
    """
    with warnings.catch_warnings(), pytest.MonkeyPatch.context() as mp:
        warnings.simplefilter("ignore")
        if SC_ZOOM_FIXED is not None:
            mp.setattr(sc_linesearch, "_zoom", SC_ZOOM_FIXED)
        want = sc.minimize(fun, x0, method=method, jac=jac, **kwargs)
        got = rl.minimize(fun, x0, method=method, jac=jac, **kwargs)
    assert (got.status, got.success, got.message) == (want.status, want.success, want.message)
    assert got.fun == pytest.approx(want.fun, abs=solver_abs_thresh, rel=solver_rel_thresh)
    assert np.asarray(got.x) == pytest.approx(want.x, abs=solver_abs_thresh, rel=solver_rel_thresh)
    return want, got

class Testminimize_gradient:
    @pytest.mark.parametrize("method", GRAD_METHODS)
    @pytest.mark.parametrize("fun, x0, jac", [
        (sc.rosen, [1.3, 0.7, 0.8], sc.rosen_der),
        (sc.rosen, [-1.2, 1.0, 0.5, -0.3, 2.0], sc.rosen_der),
        (quadratic, [3.0, -4.0, 1.0], quad_der),
        (beale, [1.0, 1.0], None),
        (himmelblau, [0.0, 0.0], None),
    ])
    def test_01(self, method, fun, x0, jac):
        # Gradient methods agree with SciPy
        assert_agrees_with_scipy(method, fun, x0, jac)

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_02(self, method):
        # Gradient methods find the minimum
        res = rl.minimize(sc.rosen, [1.3, 0.7, 0.8], method=method, jac=sc.rosen_der)
        assert res.success
        assert np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)
        assert max(abs(v) for v in res.jac) <= scipy_gtol

    @pytest.mark.parametrize("method", GRAD_METHODS)
    @pytest.mark.parametrize("jac", [None, "2-point", "3-point", True])
    def test_03(self, method, jac):
        # Every gradient mode converges
        fun = (lambda x: (sc.rosen(x), sc.rosen_der(x))) if jac is True else sc.rosen
        res = rl.minimize(fun, [1.3, 0.7, 0.8], method=method, jac=jac)
        # Not `success`: with a forward-difference gradient the line search runs out
        # of precision near the minimum before `gtol` is met, in SciPy too. What
        # matters is where it stopped.
        assert np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)
        # A finite-difference gradient costs evaluations of `fun`; an analytic one
        # does not, which is the whole point of supplying it.
        assert (res.nfev > res.njev) is (jac is not True)

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_04(self, method):
        # Reports `jac` and counts
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=method, jac=sc.rosen_der)
        assert len(res.jac) == 2
        assert res.njev >= 1 and res.nfev >= 1
        assert ("hess_inv" in res) is (method == "BFGS")

    def test_05(self):
        # BFGS `hess_inv` approximates the inverse Hessian
        res = rl.minimize(sc.rosen, [1.3, 0.7], method="BFGS", jac=sc.rosen_der)
        h = np.asarray(res.hess_inv)
        assert h.shape == (2, 2)
        assert np.array_equal(h, h.T)                       # symmetric by construction
        assert np.all(np.linalg.eigvalsh(h) > 0)            # and positive definite
        want = sc.minimize(sc.rosen, [1.3, 0.7], method="BFGS", jac=sc.rosen_der)
        assert h == pytest.approx(want.hess_inv, abs=solver_abs_thresh, rel=solver_rel_thresh)

    @pytest.mark.parametrize("method", GRAD_METHODS)
    @pytest.mark.parametrize("options", [
        {"gtol": 1e-10},
        {"norm": 2.0},
        {"maxiter": 5},
        {"return_all": True},
        {"c1": 1e-3, "c2": 0.5},
        {"eps": 1e-6},
    ])
    def test_06(self, method, options):
        # Gradient options agree with SciPy
        assert_agrees_with_scipy(method, sc.rosen, [1.3, 0.7], sc.rosen_der if "eps" not in options else None,
                                 options=options)

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_07(self, method):
        # `tol` sets `gtol`
        assert_agrees_with_scipy(method, sc.rosen, [1.3, 0.7], sc.rosen_der, tol=1e-8)

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_08(self, method):
        # `maxiter` reports the limit
        res = rl.minimize(sc.rosen, [1.3, 0.7, 0.8], method=method, jac=sc.rosen_der, options={"maxiter": 3})
        assert (res.nit, res.status, res.success) == (3, 1, False)
        assert res.message == "Maximum number of iterations has been exceeded."

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_09(self, method):
        # `return_all` records each iteration
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=method, jac=sc.rosen_der, options={"return_all": True})
        assert len(res.allvecs) == res.nit + 1
        assert np.array_equal(res.allvecs[0], np.asarray([1.3, 0.7]))
        assert np.array_equal(res.allvecs[-1], np.asarray(res.x))

    def test_10(self):
        # BFGS accepts a starting inverse Hessian
        res = rl.minimize(sc.rosen, [1.3, 0.7], method="BFGS", jac=sc.rosen_der,
                          options={"hess_inv0": np.array([[2.0, 0.0], [0.0, 3.0]])})
        assert res.success
        assert np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)

    @pytest.mark.parametrize("hess_inv0, match", [
        (np.array([[1.0, 2.0], [0.0, 1.0]]), "positive definite"),   # not symmetric
        (np.array([[1.0, 0.0], [0.0, -1.0]]), "positive definite"),  # not definite
        (np.eye(3), "one row and column per variable"),
    ])
    def test_11(self, hess_inv0, match):
        # BFGS rejects a bad starting inverse Hessian
        with pytest.raises(ValueError, match=match):
            rl.minimize(sc.rosen, [1.3, 0.7], method="BFGS", jac=sc.rosen_der,
                        options={"hess_inv0": hess_inv0})

    @pytest.mark.parametrize("method", GRAD_METHODS)
    @pytest.mark.parametrize("c1, c2", [(0.9, 0.1), (0.0, 0.9), (1e-4, 1.5)])
    def test_12(self, method, c1, c2):
        # Rejects Wolfe parameters out of order
        with pytest.raises(ValueError, match="0 < c1 < c2 < 1"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=method, jac=sc.rosen_der,
                        options={"c1": c1, "c2": c2})

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_13(self, method):
        # Gradient callbacks
        seen = []
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=method, jac=sc.rosen_der,
                          callback=lambda xk: seen.append(np.copy(xk)))
        assert len(seen) == res.nit
        assert np.array_equal(seen[-1], np.asarray(res.x))

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_14(self, method):
        # Gradient callback `StopIteration`
        def stopper(intermediate_result):
            if intermediate_result.fun < 1.0:
                raise StopIteration
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=method, jac=sc.rosen_der, callback=stopper)
        assert (res.status, res.success) == (99, False)
        assert res.message == "`callback` raised `StopIteration`."

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_15(self, method):
        # Gradient exceptions keep their type
        with pytest.raises(ZeroDivisionError):
            rl.minimize(lambda x: 1 / 0, [1.0, 2.0], method=method)
        with pytest.raises(KeyError):
            rl.minimize(sc.rosen, [1.0, 2.0], method=method, jac=lambda x: {}["k"])

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_16(self, method):
        # Gradient methods warn about bounds
        with pytest.warns(RuntimeWarning, match="cannot handle bounds"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=method, jac=sc.rosen_der, bounds=[(0.0, 2.0)] * 2)

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_17(self, method):
        # Gradient methods warn about unknown options
        with pytest.warns(rl.OptimizeWarning, match="Unknown solver options: bogus"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=method, jac=sc.rosen_der, options={"bogus": 1})

    def test_18(self):
        # Rejects a gradient of the wrong length
        with pytest.raises(ValueError, match=r"shape \(2,\)"):
            rl.minimize(sc.rosen, [1.3, 0.7], method="BFGS", jac=lambda x: np.zeros(3))

    def test_19(self):
        # Rejects complex step differences
        with pytest.raises(NotImplementedError, match="cs"):
            rl.minimize(sc.rosen, [1.3, 0.7], method="BFGS", jac="cs")

    @pytest.mark.parametrize("method", GRAD_METHODS)
    def test_20(self, method):
        # Line search failure is reported
        # |x|^0.6 has an unbounded second derivative at 0, so the line search runs
        # out of precision before the gradient test is met.
        res = rl.minimize(lambda x: float(np.sum(np.abs(x) ** 0.6)), [1.0, -2.0], method=method)
        assert not res.success
        assert res.message in (
            "Desired error not necessarily achieved due to precision loss.",
            "Maximum number of iterations has been exceeded.",
        )

#-----------------------------------------------------------------------------#
# ---- MINIMIZE: NEWTON-CG
#-----------------------------------------------------------------------------#
NCG = "Newton-CG"
def quad_hess(x):
    return 2 * np.eye(len(x))

def quad_hessp(x, p):
    return 2 * np.asarray(p, dtype=float)

def assert_newton_cg_matches_scipy(fun, x0, jac, exact_counts=True, **kwargs):
    """Newton-CG reaches SciPy's counts exactly, because the truncated-CG loop
    makes the same decisions; only the values drift in the last bits, from the
    same BLAS-versus-loop difference as BFGS."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = sc.minimize(fun, x0, method=NCG, jac=jac, **kwargs)
        got = rl.minimize(fun, x0, method=NCG, jac=jac, **kwargs)
    assert (got.status, got.success, got.message) == (want.status, want.success, want.message)
    assert got.fun == pytest.approx(want.fun, abs=solver_abs_thresh, rel=solver_rel_thresh)
    if exact_counts:
        assert (got.nit, got.nhev) == (want.nit, want.nhev)
        # One more `f` and `g` evaluation is allowed, and only when it bought a
        # better answer: SciPy's absolute 3ε curvature test can end a run with a
        # zero step where rustylab's scale-free test takes a real Newton step
        # (on rosen from [1.3, 0.7] with tol=1e-9: f = 0 against 2.8e-23).
        extra = (got.nfev - want.nfev, got.njev - want.njev)
        if "hess" in kwargs or "hessp" in kwargs:
            assert extra == (0, 0) or (extra == (1, 1) and got.fun < want.fun)
        else:
            # Products by differenced gradients reuse ∇f(xₖ) instead of
            # re-evaluating it, so rustylab can only spend fewer gradients.
            assert extra[0] == 0 or (extra[0] == 1 and got.fun < want.fun)
            assert got.njev <= want.njev + extra[0]
    return want, got

class Testminimize_newton_cg:
    @pytest.mark.parametrize("hess_kwargs", [
        {},                                                    # products from differences of gradients
        {"hess": sc.rosen_hess},                               # a dense Hessian per iteration
        {"hessp": sc.rosen_hess_prod},                         # products only
        {"hess": sc.rosen_hess, "hessp": sc.rosen_hess_prod},  # hess wins
    ])
    def test_01(self, hess_kwargs):
        # Every Hessian mode matches SciPy
        assert_newton_cg_matches_scipy(sc.rosen, [1.3, 0.7, 0.8], sc.rosen_der, **hess_kwargs)

    @pytest.mark.parametrize("hess_kwargs", [{}, {"hess": quad_hess}, {"hessp": quad_hessp}])
    def test_02(self, hess_kwargs):
        # Solves a quadratic
        res = rl.minimize(quadratic, [3.0, -4.0, 1.0], method=NCG, jac=quad_der, **hess_kwargs)
        assert res.success
        assert np.asarray(res.x) == pytest.approx(0.0, abs=solver_abs_thresh, rel=solver_rel_thresh)

    def test_03(self):
        # Counts Hessian evaluations per mode
        x0 = [1.3, 0.7, 0.8]
        fd = rl.minimize(sc.rosen, x0, method=NCG, jac=sc.rosen_der)
        dense = rl.minimize(sc.rosen, x0, method=NCG, jac=sc.rosen_der, hess=sc.rosen_hess)
        prod = rl.minimize(sc.rosen, x0, method=NCG, jac=sc.rosen_der, hessp=sc.rosen_hess_prod)
        # No Hessian at all: the work shows up as extra gradients, not `nhev`.
        assert fd.nhev == 0 and fd.njev > dense.njev
        # A dense Hessian is formed once per iteration; products are one per inner
        # CG step, so there are at least as many of them.
        assert dense.nhev == dense.nit
        assert prod.nhev >= prod.nit

    @pytest.mark.parametrize("jac", [None, False, "2-point", "3-point"])
    def test_04(self, jac):
        # Requires a real gradient
        with pytest.raises(ValueError, match="Jacobian is required for Newton-CG method"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=jac)

    def test_05(self):
        # Accepts `jac=True`
        res = rl.minimize(lambda x: (sc.rosen(x), sc.rosen_der(x)), [1.3, 0.7], method=NCG, jac=True)
        assert np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)

    @pytest.mark.parametrize("kwargs", [{"hess": "2-point"}, {"hessp": "3-point"}])
    def test_06(self, kwargs):
        # Rejects finite-difference Hessians
        with pytest.raises(NotImplementedError, match="not supported yet"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, **kwargs)

    @pytest.mark.parametrize("options", [
        {"xtol": 1e-10},
        {"maxiter": 3},
        {"return_all": True},
        {"c1": 1e-3, "c2": 0.5},
        {"eps": 1e-6},
    ])
    def test_07(self, options):
        # Options match SciPy
        hess = {"hess": sc.rosen_hess} if "eps" not in options else {}
        assert_newton_cg_matches_scipy(sc.rosen, [1.3, 0.7], sc.rosen_der, **hess, options=options)

    def test_08(self):
        # `tol` sets `xtol`
        assert_newton_cg_matches_scipy(sc.rosen, [1.3, 0.7], sc.rosen_der, hess=sc.rosen_hess, tol=1e-9)

    def test_09(self):
        # `maxiter` reports the limit
        res = rl.minimize(sc.rosen, [1.3, 0.7, 0.8], method=NCG, jac=sc.rosen_der, hess=sc.rosen_hess,
                          options={"maxiter": 3})
        assert (res.nit, res.status, res.success) == (3, 1, False)
        assert res.message == "Warning: Maximum number of iterations has been exceeded."

    def test_10(self):
        # Handles an indefinite Hessian
        # A saddle: CG meets negative curvature on the first inner step and falls
        # back to steepest descent rather than walking uphill.
        saddle = lambda x: float(x[0]**2 - x[1]**2)
        res = rl.minimize(saddle, [1.0, 0.5], method=NCG,
                          jac=lambda x: np.array([2*x[0], -2*x[1]]),
                          hess=lambda x: np.array([[2.0, 0.0], [0.0, -2.0]]),
                          options={"maxiter": 5})
        assert res.fun < saddle([1.0, 0.5])

    def test_11(self):
        # Reports `jac` and `nhev`
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, hess=sc.rosen_hess)
        assert len(res.jac) == 2
        assert "nhev" in res and "hess_inv" not in res
        assert res.keys() == ["message", "success", "status", "fun", "x", "nit",
                              "jac", "nfev", "njev", "nhev"]

    def test_12(self):
        # `return_all` records each iteration
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, hess=sc.rosen_hess,
                          options={"return_all": True})
        assert len(res.allvecs) == res.nit + 1
        assert np.array_equal(res.allvecs[-1], np.asarray(res.x))

    def test_13(self):
        # Callback `StopIteration`
        def stopper(intermediate_result):
            if intermediate_result.fun < 1.0:
                raise StopIteration
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, hess=sc.rosen_hess,
                          callback=stopper)
        assert (res.status, res.success) == (99, False)
        assert res.message == "`callback` raised `StopIteration`."

    @pytest.mark.parametrize("kwargs, exc", [
        ({"hess": lambda x: 1 / 0}, ZeroDivisionError),
        ({"hessp": lambda x, p: {}["k"]}, KeyError),
    ])
    def test_14(self, kwargs, exc):
        # Hessian exceptions keep their type
        with pytest.raises(exc):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, **kwargs)

    def test_15(self):
        # Rejects a Hessian of the wrong shape
        with pytest.raises(ValueError, match=r"\(2, 2\) matrix"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, hess=lambda x: np.eye(3))

    def test_16(self):
        # Accepts `args` for every callable
        res = rl.minimize(lambda x, a: a * quadratic(x), [2.0, 1.0], method=NCG, args=(3.0,),
                          jac=lambda x, a: a * quad_der(x),
                          hess=lambda x, a: a * quad_hess(x))
        assert res.success and np.asarray(res.x) == pytest.approx(0.0, abs=solver_abs_thresh, rel=solver_rel_thresh)

    def test_17(self):
        # Warns about unknown options
        with pytest.warns(rl.OptimizeWarning, match="Unknown solver options: bogus"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, options={"bogus": 1})

    def test_18(self):
        # Does not warn about Hessians
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # any warning fails the test
            rl.minimize(sc.rosen, [1.3, 0.7], method=NCG, jac=sc.rosen_der, hess=sc.rosen_hess,
                        hessp=sc.rosen_hess_prod)

    @pytest.mark.parametrize("method", ["BFGS", "CG", "Nelder-Mead"])
    def test_19(self, method):
        # Other methods still warn about Hessians
        kwargs = {} if method == NM else {"jac": sc.rosen_der}
        with pytest.warns(RuntimeWarning, match="does not use Hessian information"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=method, hess=sc.rosen_hess, **kwargs)

#-----------------------------------------------------------------------------#
# ---- MINIMIZE: POWELL
#-----------------------------------------------------------------------------#
POWELL = "Powell"

def assert_powell_matches_scipy(fun, x0, **kwargs):
    """Powell agrees with SciPy to the last bits, bounds included: it reaches no
    BLAS call, so there is nothing to drift."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # SciPy mutates a supplied `direc` in place, so give each run its own.
        want = sc.minimize(fun, x0, method=POWELL, **copy.deepcopy(kwargs))
        got = rl.minimize(fun, x0, method=POWELL, **copy.deepcopy(kwargs))
    assert np.asarray(got.x) == pytest.approx(want.x, abs=abs_thresh, rel=rel_thresh)
    assert got.fun == pytest.approx(want.fun, abs=abs_thresh, rel=rel_thresh)
    assert (want.nit, want.nfev) == (got.nit, got.nfev)
    assert (want.status, want.success, want.message) == (got.status, got.success, got.message)
    assert np.asarray(got.direc) == pytest.approx(want.direc, abs=abs_thresh, rel=rel_thresh)
    return want, got

class Testminimize_powell:
    @pytest.mark.parametrize("fun, x0", [
        (sc.rosen, [1.3, 0.7]),
        (sc.rosen, [1.3, 0.7, 0.8]),
        (sc.rosen, [-1.2, 1.0, 0.5, -0.3, 2.0]),
        (sc.rosen, [0.0, 0.0]),
        (quadratic, [3.0, -4.0, 1.0]),
        (beale, [1.0, 1.0]),
        (lambda x: 1.0, [1.0, 2.0]),
        (lambda x: float(np.abs(x).sum()), [1.5, -2.5]),
    ])
    def test_01(self, fun, x0):
        # Matches SciPy
        assert_powell_matches_scipy(fun, x0)

    @pytest.mark.parametrize("options", [
        {"xtol": 1e-8, "ftol": 1e-10},
        {"maxiter": 2},
        {"maxfev": 50},
        {"maxiter": 3, "maxfev": 120},
        {"return_all": True},
        {"direc": np.array([[1.0, 1.0], [0.0, 1.0]])},
    ])
    def test_02(self, options):
        # Options match SciPy
        assert_powell_matches_scipy(sc.rosen, [1.3, 0.7], options=options)

    def test_03(self):
        # `tol` sets both tolerances
        assert_powell_matches_scipy(sc.rosen, [1.3, 0.7], tol=1e-8)

    @pytest.mark.parametrize("bounds", [
        [(0.0, 0.5), (0.0, 0.5)],
        [(0.0, None), (0.0, None)],        # bounded below only
        [(None, 0.9), (None, 0.9)],        # bounded above only
        [(0.0, None), (None, 0.9)],        # one of each
        [(0.3, 0.3), (0.0, 1.0)],          # a fixed variable
        [(-10.0, 10.0), (-10.0, 10.0)],    # bounds that never bind
    ])
    def test_04(self, bounds):
        # Bounds match SciPy
        _, got = assert_powell_matches_scipy(sc.rosen, [0.3, 0.3], bounds=bounds)
        lo = [b[0] if b[0] is not None else -math.inf for b in bounds]
        hi = [b[1] if b[1] is not None else math.inf for b in bounds]
        assert all(l <= v <= h for v, l, h in zip(got.x, lo, hi))

    def test_05(self):
        """Unlike Nelder-Mead, which clips, Powell shortens each line search, so
        the objective is never called outside the box."""
        seen = []
        def fun(x):
            seen.append(np.copy(x))
            return sc.rosen(x)
        rl.minimize(fun, [0.3, 0.3], method=POWELL, bounds=[(0.0, 0.5), (0.0, 0.5)])
        pts = np.array(seen)
        assert np.all(pts >= 0.0) and np.all(pts <= 0.5)

    def test_06(self):
        # `x0` outside bounds warns
        with pytest.warns(rl.OptimizeWarning, match="not within the specified bounds"):
            rl.minimize(sc.rosen, [5.0, -5.0], method=POWELL, bounds=[(0.0, 0.5), (0.0, 0.5)])

    def test_07(self):
        # `args` are passed through
        assert_powell_matches_scipy(lambda x, a, b: a * quadratic(x) + b, [2.0, 1.0], args=(3.0, 1.0))

    def test_08(self):
        # Callback sees every sweep
        seen_sp, seen_rl = [], []
        sc.minimize(sc.rosen, [1.3, 0.7], method=POWELL, callback=lambda xk: seen_sp.append(np.copy(xk)))
        rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL, callback=lambda xk: seen_rl.append(np.copy(xk)))
        assert len(seen_rl) == len(seen_sp)
        assert all(b == pytest.approx(a, abs=abs_thresh, rel=rel_thresh) for a, b in zip(seen_sp, seen_rl))

    def test_09(self):
        # Callback `StopIteration`
        def stopper(intermediate_result):
            if intermediate_result.fun < 1.0:
                raise StopIteration
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL, callback=stopper)
        assert (res.status, res.success) == (99, False)
        assert res.message == "`callback` raised `StopIteration`."

    def test_10(self):
        # Reports `direc`
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL)
        assert np.asarray(res.direc).shape == (2, 2)
        assert res.keys() == ["message", "success", "status", "fun", "x", "nit", "direc", "nfev"]

    def test_11(self):
        """SciPy updates the array it was handed; we copy it, so a caller can reuse
        the same starting direction set for several runs."""
        direc = np.array([[1.0, 1.0], [0.0, 1.0]])
        before = direc.copy()
        rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL, options={"direc": direc})
        assert np.array_equal(direc, before)

    def test_12(self):
        # Warns about a rank-deficient `direc`
        with pytest.warns(rl.OptimizeWarning, match="not full rank"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL,
                        options={"direc": np.array([[1.0, 1.0], [2.0, 2.0]])})

    def test_13(self):
        # Rejects a `direc` of the wrong size
        with pytest.raises(ValueError, match="one row and column per variable"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL, options={"direc": np.eye(3)})

    def test_14(self):
        # `return_all` records each sweep
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL, options={"return_all": True})
        assert len(res.allvecs) == res.nit + 1
        assert np.array_equal(res.allvecs[-1], np.asarray(res.x))

    def test_15(self):
        # Objective exception keeps its type
        with pytest.raises(ZeroDivisionError):
            rl.minimize(lambda x: 1 / 0, [1.3, 0.7], method=POWELL)

    def test_16(self):
        # Warns about unknown options
        with pytest.warns(rl.OptimizeWarning, match="Unknown solver options: bogus"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL, options={"bogus": 1})

    def test_17(self):
        # Warns about a gradient
        with pytest.warns(RuntimeWarning, match="does not use gradient information"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=POWELL, jac=sc.rosen_der)

    @pytest.mark.parametrize("method, category", [
        (NM, RuntimeWarning),
        ("Powell", RuntimeWarning),
        ("BFGS", None),      # OptimizeWarning, checked below
        ("CG", None),
        (NCG, None),
    ])
    def test_18(self, method, category):
        """`disp` reports the outcome; on failure SciPy warns, and which category it
        uses differs by method."""
        expected = category or rl.OptimizeWarning
        kwargs = {} if method in (NM, "Powell") else {"jac": sc.rosen_der}
        with pytest.warns(expected, match="Maximum number of iterations"):
            rl.minimize(sc.rosen, [1.3, 0.7, 0.8], method=method,
                        options={"disp": True, "maxiter": 1}, **kwargs)

    @pytest.mark.parametrize("method, kwargs", [
        (NM, {}),
        ("Powell", {}),
        ("BFGS", {"jac": sc.rosen_der}),
        ("CG", {"jac": sc.rosen_der}),
        # With products differenced from gradients, rustylab reuses ∇f(xₖ) and so
        # reports fewer gradient evaluations; an exact Hessian keeps counts equal.
        (NCG, {"jac": sc.rosen_der, "hess": sc.rosen_hess}),
        (NCG, {"jac": sc.rosen_der, "hessp": sc.rosen_hess_prod}),
    ])
    def test_19(self, method, kwargs, capsys):
        # `disp` prints the same report as SciPy on success
        with pytest.MonkeyPatch.context() as mp:
            if SC_ZOOM_FIXED is not None:
                mp.setattr(sc_linesearch, "_zoom", SC_ZOOM_FIXED)
            sc.minimize(sc.rosen, [1.3, 0.7], method=method, options={"disp": True}, **kwargs)
        want = capsys.readouterr().out
        rl.minimize(sc.rosen, [1.3, 0.7], method=method, options={"disp": True}, **kwargs)
        assert capsys.readouterr().out == want

#-----------------------------------------------------------------------------#
# ---- MINIMIZE: L-BFGS-B (UNBOUNDED)
#-----------------------------------------------------------------------------#
LBFGSB = "L-BFGS-B"

def assert_lbfgsb_matches_scipy(fun, x0, jac=None, exact_counts=True, **kwargs):
    """With an analytic gradient the iteration counts match SciPy's exactly;
    only the values drift in the last bits, since SciPy's L-BFGS-B is compiled
    Fortran over BLAS."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = sc.minimize(fun, x0, method=LBFGSB, jac=jac, **kwargs)
        got = rl.minimize(fun, x0, method=LBFGSB, jac=jac, **kwargs)
    assert (got.status, got.success, got.message) == (want.status, want.success, want.message)
    assert got.fun == pytest.approx(want.fun, abs=solver_abs_thresh, rel=solver_rel_thresh)
    assert np.asarray(got.x) == pytest.approx(want.x, abs=solver_abs_thresh, rel=solver_rel_thresh)
    if exact_counts:
        assert (got.nit, got.nfev, got.njev) == (want.nit, want.nfev, want.njev)
    return want, got

class Testminimize_lbfgsb:
    @pytest.mark.parametrize("fun, x0, jac", [
        (sc.rosen, [1.3, 0.7], sc.rosen_der),
        (sc.rosen, [1.3, 0.7, 0.8], sc.rosen_der),
        (sc.rosen, [-1.2, 1.0, 0.5, -0.3, 2.0], sc.rosen_der),
        (sc.rosen, list(np.linspace(-1.2, 1.0, 20)), sc.rosen_der),
        (quadratic, [3.0, -4.0, 1.0], quad_der),
        (beale, [1.0, 1.0], None),
    ])
    def test_01(self, fun, x0, jac):
        # Matches SciPy
        assert_lbfgsb_matches_scipy(fun, x0, jac)

    def test_02(self):
        # Finds the minimum
        res = rl.minimize(sc.rosen, [1.3, 0.7, 0.8], method=LBFGSB, jac=sc.rosen_der)
        assert res.success
        assert np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)
        assert res.message == "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL"

    @pytest.mark.parametrize("jac", [None, "2-point", "3-point", True])
    def test_03(self, jac):
        # Every gradient mode converges
        fun = (lambda x: (sc.rosen(x), sc.rosen_der(x))) if jac is True else sc.rosen
        res = rl.minimize(fun, [1.3, 0.7, 0.8], method=LBFGSB, jac=jac)
        assert res.success
        assert np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)

    def test_04(self):
        """Unlike BFGS, whose default finite-difference step scales with `x`,
        L-BFGS-B uses a flat `eps` of 1e-8 - and matching that matters, because it
        changes every gradient."""
        from scipy.optimize._optimize import _prepare_scalar_function
        x = np.array([1.3, 0.7, 0.8])
        want = _prepare_scalar_function(sc.rosen, x, jac=None, epsilon=1e-8).grad(x)
        # A huge `gtol` stops before the first iteration, so `jac` is at `x0`.
        got = rl.minimize(sc.rosen, list(x), method=LBFGSB, options={"gtol": 1e9}).jac
        assert np.asarray(got) == pytest.approx(want, abs=abs_thresh, rel=rel_thresh)

    @pytest.mark.parametrize("options", [
        {"maxcor": 1},
        {"maxcor": 3},
        {"gtol": 1e-2},
        {"gtol": 1e9},          # converged before the first iteration
        {"ftol": 1e-2},
        {"ftol": 0.9},          # converged after one iteration
        {"maxiter": 0},         # one iteration still happens, then the limit bites
        {"maxiter": 3},
        {"maxfun": 1},
        {"maxfun": 5},
        {"maxls": 3},
        {"maxls": 20},
    ])
    def test_05(self, options):
        # Options match SciPy
        assert_lbfgsb_matches_scipy(sc.rosen, [1.3, 0.7, 0.8], sc.rosen_der, options=options)

    def test_06(self):
        # `tol` sets `gtol`
        assert_lbfgsb_matches_scipy(sc.rosen, [1.3, 0.7], sc.rosen_der, tol=1e-8)

    @pytest.mark.parametrize("options, message", [
        ({"gtol": 1e9}, "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL"),
        ({"ftol": 0.9}, "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH"),
        ({"maxiter": 3}, "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"),
        ({"maxfun": 5}, "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT"),
    ])
    def test_07(self, options, message):
        # Reports SciPy's messages
        res = rl.minimize(sc.rosen, [1.3, 0.7, 0.8], method=LBFGSB, jac=sc.rosen_der, options=options)
        assert res.message == message

    def test_08(self):
        # Rejects a zero line search budget
        with pytest.raises(ValueError, match="maxls must be positive"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der, options={"maxls": 0})

    def test_09(self):
        """SciPy's rule, and now ours: bounds select L-BFGS-B without being asked."""
        res = rl.minimize(sc.rosen, [1.3, 0.7], jac=sc.rosen_der, bounds=[(0.0, 2.0)] * 2)
        want = sc.minimize(sc.rosen, [1.3, 0.7], jac=sc.rosen_der, bounds=[(0.0, 2.0)] * 2)
        assert "hess_inv" in res
        assert (res.nit, res.nfev, res.njev, res.status) == (want.nit, want.nfev, want.njev, want.status)

    def test_10(self):
        """A line search that fails is blamed on the stored curvature: the memory is
        dropped and the iteration retried from steepest descent, rather than the run
        being abandoned."""
        res = rl.minimize(lambda x: float(np.sum(np.abs(x) ** 1.1)), [1.0, -2.0], method=LBFGSB,
                          jac=lambda x: 1.1 * np.sign(x) * np.abs(x) ** 0.1)
        assert res.fun == pytest.approx(0.0, abs=solver_abs_thresh, rel=solver_rel_thresh)

    def test_11(self):
        # `hess_inv` is the correction pairs
        res = rl.minimize(sc.rosen, [1.3, 0.7, 0.8], method=LBFGSB, jac=sc.rosen_der)
        h = res.hess_inv
        assert h.shape == (3, 3)
        dense = np.asarray(h.todense())
        assert dense == pytest.approx(dense.T, abs=abs_thresh, rel=rel_thresh)            # symmetric
        assert np.all(np.linalg.eigvalsh(dense) > 0)            # and positive definite
        assert np.asarray(h.matvec([1.0, 0.0, 0.0])) == pytest.approx(dense[:, 0], abs=abs_thresh, rel=rel_thresh)
        assert np.asarray(h.dot([0.0, 1.0, 0.0])) == pytest.approx(dense[:, 1], abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        """On a quadratic the operator should approach the exact inverse Hessian."""
        a = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
        res = rl.minimize(lambda x: 0.5 * float(np.asarray(x) @ a @ np.asarray(x)),
                          [1.0, -2.0, 3.0], method=LBFGSB, jac=lambda x: a @ np.asarray(x))
        assert np.max(np.abs(np.asarray(res.hess_inv.todense()) - np.linalg.inv(a))) < 0.3

    def test_13(self):
        # `hess_inv` rejects a wrong length vector
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der)
        with pytest.raises(ValueError, match="length 2"):
            res.hess_inv.matvec([1.0, 2.0, 3.0])

    def test_14(self):
        # Result fields and order
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der)
        # SciPy prints `hess_inv` last for this method, unlike BFGS.
        assert res.keys() == ["message", "success", "status", "fun", "x", "nit",
                              "jac", "nfev", "njev", "hess_inv"]
        want = sc.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der)
        assert repr(res) == repr(want)

    def test_15(self):
        # Callback `StopIteration`
        def stopper(intermediate_result):
            if intermediate_result.fun < 1.0:
                raise StopIteration
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der, callback=stopper)
        assert (res.status, res.success) == (99, False)
        assert res.message == "`callback` raised `StopIteration`."

    def test_16(self):
        # Callback sees every iteration
        seen = []
        res = rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der,
                          callback=lambda xk: seen.append(np.copy(xk)))
        assert len(seen) == res.nit
        assert np.array_equal(seen[-1], np.asarray(res.x))

    def test_17(self):
        # Exceptions keep their type
        with pytest.raises(ZeroDivisionError):
            rl.minimize(lambda x: 1 / 0, [1.3, 0.7], method=LBFGSB)
        with pytest.raises(KeyError):
            rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=lambda x: {}["k"])

    def test_18(self):
        # Warns about unknown options
        # `disp` is not one of its options, in SciPy either.
        with pytest.warns(rl.OptimizeWarning, match="Unknown solver options: disp"):
            rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der, options={"disp": True})

    def test_19(self):
        """SciPy warns twice: once that the method has no iterate history, then again
        that the key is not one of its options."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rl.OptimizeWarning)
            with pytest.warns(RuntimeWarning, match="does not support the return_all option"):
                rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der,
                            options={"return_all": True})

    @pytest.mark.parametrize("dim", [2, 3, 5, 8])
    def test_20(self, dim):
        """The projected-gradient norm, the feasible-step ceiling and the Cauchy
        point all collapse to what the unbounded code did before they existed, so an
        unbounded run must still agree with SciPy exactly, iteration counts and all.
        Guards the bounded arithmetic against leaking into the free case."""
        rng = np.random.default_rng(dim)
        for _ in range(8):
            x0 = list(rng.uniform(-1.5, 1.5, dim))
            got = rl.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der)
            want = sc.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der)
            assert (got.nit, got.nfev, got.njev, got.status) == \
                   (want.nit, want.nfev, want.njev, want.status)
            assert np.asarray(got.x) == pytest.approx(want.x, abs=solver_abs_thresh, rel=solver_rel_thresh)

    def test_21(self):
        # Stops before the first iteration on a zero memory, as SciPy does
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = sc.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der,
                               options={"maxcor": 0})
            got = rl.minimize(sc.rosen, [1.3, 0.7], method=LBFGSB, jac=sc.rosen_der,
                              options={"maxcor": 0})
        assert (got.status, got.success, got.message) == (want.status, want.success, want.message)
        assert (got.nit, got.nfev, got.njev) == (want.nit, want.nfev, want.njev)
        assert np.asarray(got.x) == pytest.approx(want.x, abs=abs_thresh, rel=rel_thresh)
        # SciPy reports an unevaluated 0.0 here; ours is the real value at x0.
        assert got.fun == pytest.approx(sc.rosen([1.3, 0.7]), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- MINIMIZE: L-BFGS-B (BOUNDED)
#-----------------------------------------------------------------------------#
def bounded_box(rng, n, infinite=0.0, pinned=0.0):
    lb = rng.uniform(-2.0, -0.05, n)
    ub = rng.uniform(0.05, 2.0, n)
    for i in range(n):
        if rng.random() < infinite:
            lb[i] = -np.inf
        if rng.random() < infinite:
            ub[i] = np.inf
        if rng.random() < pinned:
            lb[i] = ub[i] = rng.uniform(-1.0, 1.0)
    return list(zip([None if not np.isfinite(v) else v for v in lb],
                    [None if not np.isfinite(v) else v for v in ub]))

def projected_gradient(res, lo, hi):
    """Largest component of the projected gradient: zero exactly where the run
    is stationary or pinned against the bound the gradient pushes into."""
    g = np.asarray(res.jac); x = np.asarray(res.x)
    return np.max(np.abs(np.where(g < 0, np.maximum(x - hi, g),
                                  np.minimum(x - lo, g))))

class Testminimize_lbfgsb_bounded:
    @pytest.mark.parametrize("n, seed", [(2, 1), (3, 2), (5, 3), (8, 4), (20, 5)])
    def test_01(self, n, seed):
        # Matches SciPy
        rng = np.random.default_rng(seed)
        for _ in range(6):
            bounds = bounded_box(rng, n, infinite=0.2)
            lo = np.array([-np.inf if b[0] is None else b[0] for b in bounds])
            hi = np.array([np.inf if b[1] is None else b[1] for b in bounds])
            x0 = list(np.clip(rng.uniform(-2, 2, n), lo, hi))
            got = rl.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
            want = sc.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
            assert (got.nit, got.nfev, got.njev, got.status, got.message) == \
                   (want.nit, want.nfev, want.njev, want.status, want.message)
            assert got.fun == pytest.approx(want.fun, abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        """Including the finite-difference probes, which have to be steered inside
        the box rather than stepped blindly."""
        rng = np.random.default_rng(99)
        for jac in (sc.rosen_der, None, "2-point", "3-point"):
            for _ in range(8):
                n = int(rng.integers(2, 7))
                bounds = bounded_box(rng, n)
                lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
                seen = []

                def watched(x, seen=seen):
                    seen.append(np.copy(x))
                    return sc.rosen(x)

                rl.minimize(watched, list(np.clip(rng.uniform(-2, 2, n), lo, hi)),
                            method=LBFGSB, jac=jac, bounds=bounds)
                assert seen, "the objective was never called"
                for p in seen:
                    assert np.all(p >= lo) and np.all(p <= hi)

    def test_03(self):
        """The minimum of Rosenbrock on [0, 0.8]^3 sits on the first variable's
        upper bound, so the answer is only right if the active set is."""
        res = rl.minimize(sc.rosen, [0.5] * 3, method=LBFGSB, jac=sc.rosen_der, bounds=[(0, 0.8)] * 3)
        want = sc.minimize(sc.rosen, [0.5] * 3, method=LBFGSB, jac=sc.rosen_der, bounds=[(0, 0.8)] * 3)
        assert res.success
        assert res.x[0] == pytest.approx(0.8, abs=abs_thresh, rel=rel_thresh)
        assert res.fun == pytest.approx(want.fun, abs=abs_thresh, rel=rel_thresh)
        assert np.asarray(res.x) == pytest.approx(want.x, abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        """At the solution every component is either stationary or pinned against
        the bound the gradient pushes it into - the bounded optimality test. A run
        that stopped because `f` had nothing left to give need not have reached
        `gtol`, so those are held to SciPy's own projected gradient instead."""
        rng = np.random.default_rng(4)
        for _ in range(10):
            n = int(rng.integers(2, 7))
            bounds = bounded_box(rng, n)
            lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
            x0 = list(np.clip(rng.uniform(-2, 2, n), lo, hi))
            res = rl.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
            want = sc.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der, bounds=bounds)

            if "PROJECTED GRADIENT" in res.message:
                assert projected_gradient(res, lo, hi) <= scipy_gtol
            else:
                assert projected_gradient(res, lo, hi) <= max(scipy_gtol, 2.0 * projected_gradient(want, lo, hi))

    @pytest.mark.parametrize("jac", [None, "2-point", "3-point", True])
    def test_05(self, jac):
        # Every gradient mode converges
        fun = (lambda x: (sc.rosen(x), sc.rosen_der(x))) if jac is True else sc.rosen
        res = rl.minimize(fun, [0.5] * 3, method=LBFGSB, jac=jac, bounds=[(0, 0.8)] * 3)
        want = sc.minimize(fun, [0.5] * 3, method=LBFGSB, jac=jac, bounds=[(0, 0.8)] * 3)
        assert res.success
        assert res.fun == pytest.approx(want.fun, abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        """Unlike Nelder-Mead and Powell, L-BFGS-B clips silently - the warning
        those two raise comes from the methods themselves, not the dispatcher."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = rl.minimize(sc.rosen, [9.0, 9.0], method=LBFGSB, jac=sc.rosen_der, bounds=[(0, 1)] * 2)
        want = sc.minimize(sc.rosen, [9.0, 9.0], method=LBFGSB, jac=sc.rosen_der, bounds=[(0, 1)] * 2)
        assert (res.nit, res.nfev, res.njev) == (want.nit, want.nfev, want.njev)

    def test_07(self):
        """Nothing to minimize, so no iteration count and no termination code - and
        the solver is never entered, so an unknown option goes unremarked."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = rl.minimize(sc.rosen, [9.0, 9.0], method=LBFGSB,
                              bounds=[(0.5, 0.5), (0.25, 0.25)], options={"nonsense": 1})
        want = sc.minimize(sc.rosen, [9.0, 9.0], method=LBFGSB,
                           bounds=[(0.5, 0.5), (0.25, 0.25)], options={"nonsense": 1})
        assert res.message == "All independent variables were fixed by bounds."
        assert res.success and res.nfev == 1 and res.njev == 0 and res.nhev == 0
        assert np.asarray(res.x) == pytest.approx([0.5, 0.25], abs=abs_thresh, rel=rel_thresh)   # the bounds, not x0
        assert res.fun == pytest.approx(sc.rosen([0.5, 0.25]), abs=abs_thresh, rel=rel_thresh)
        assert set(res.keys()) == set(want.keys())
        assert "nit" not in res and "status" not in res
        assert repr(res) == repr(want)

    @pytest.mark.parametrize("jac", [None, "3-point"])
    def test_08(self, jac):
        """A variable fenced in at one value cannot be probed, so its derivative is
        reported as unknown and the inverse Hessian - which never saw that
        direction - is reported as unknown too, exactly as SciPy reports them."""
        bounds = [(0.3, 0.3), (-2.0, 2.0), (0.7, 0.7), (-2.0, 2.0)]
        x0 = [0.3, 0.5, 0.7, 0.1]
        res = rl.minimize(sc.rosen, x0, method=LBFGSB, jac=jac, bounds=bounds)
        want = sc.minimize(sc.rosen, x0, method=LBFGSB, jac=jac, bounds=bounds)
        assert (res.nit, res.nfev, res.njev, res.status) == (want.nit, want.nfev, want.njev, want.status)
        assert np.array_equal(np.isnan(np.asarray(res.jac)), [True, False, True, False])
        assert "hess_inv" in res and res.hess_inv is None
        assert np.asarray(res.x) == pytest.approx(want.x, abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        """With a gradient supplied there is nothing to measure and nothing to drop:
        SciPy reports the true derivative and a real operator, and so do we."""
        bounds = [(0.3, 0.3), (-2.0, 2.0), (0.7, 0.7), (-2.0, 2.0)]
        res = rl.minimize(sc.rosen, [0.3, 0.5, 0.7, 0.1], method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
        want = sc.minimize(sc.rosen, [0.3, 0.5, 0.7, 0.1], method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
        assert (res.nit, res.nfev, res.njev) == (want.nit, want.nfev, want.njev)
        assert not np.any(np.isnan(np.asarray(res.jac)))
        assert res.hess_inv.shape == (4, 4)
        assert np.asarray(res.jac) == pytest.approx(want.jac, abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        # Pinned variables stay put
        bounds = [(0.4, 0.4), (-3.0, 3.0), (0.6, 0.6)]
        res = rl.minimize(sc.rosen, [0.4, -1.0, 0.6], method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
        assert res.x[0] == 0.4 and res.x[2] == 0.6

    def test_11(self):
        # Callback and `StopIteration`
        def stopper(intermediate_result):
            if intermediate_result.fun < 1.0:
                raise StopIteration
        res = rl.minimize(sc.rosen, [0.5] * 3, method=LBFGSB, jac=sc.rosen_der,
                          bounds=[(0, 0.8)] * 3, callback=stopper)
        assert (res.status, res.success) == (99, False)
        assert np.all(np.asarray(res.x) >= 0.0) and np.all(np.asarray(res.x) <= 0.8)

    @pytest.mark.parametrize("options", [
        {"maxcor": 1}, {"maxcor": 3}, {"maxcor": 20}, {"gtol": 1e-2}, {"ftol": 1e-2},
        {"maxiter": 3}, {"maxfun": 5}, {"maxls": 3}, {"eps": 1e-7},
    ])
    def test_12(self, options):
        # Options match SciPy
        bounds = [(0, 0.8)] * 4
        got = rl.minimize(sc.rosen, [0.5] * 4, method=LBFGSB, jac=sc.rosen_der,
                          bounds=bounds, options=options)
        want = sc.minimize(sc.rosen, [0.5] * 4, method=LBFGSB, jac=sc.rosen_der,
                           bounds=bounds, options=options)
        assert (got.nit, got.nfev, got.njev, got.status, got.message) == \
               (want.nit, want.nfev, want.njev, want.status, want.message)

    def test_13(self):
        """A box narrow enough that the Cauchy point pins variables on the first
        step, which is the path subspace minimization exists to handle."""
        rng = np.random.default_rng(6)
        for _ in range(12):
            n = int(rng.integers(2, 7))
            centre = rng.uniform(-1, 1, n); half = rng.uniform(0.01, 0.3, n)
            bounds = list(zip(centre - half, centre + half))
            x0 = list(np.clip(rng.uniform(-2, 2, n), centre - half, centre + half))
            got = rl.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
            want = sc.minimize(sc.rosen, x0, method=LBFGSB, jac=sc.rosen_der, bounds=bounds)
            # Counts are compared in bulk by the parity test above; a tight box can
            # leave the two a step apart. What must hold here is that pinning every
            # variable it should has not cost any accuracy.
            assert got.status == want.status
            assert got.fun == pytest.approx(want.fun, abs=abs_thresh, rel=rel_thresh)
            assert np.all(np.asarray(got.x) >= centre - half)
            assert np.all(np.asarray(got.x) <= centre + half)

#-----------------------------------------------------------------------------#
# ---- BOUNDS(lb = None, ub = None, keep_feasible = None)
#-----------------------------------------------------------------------------#
class TestBounds:
    @pytest.mark.parametrize("spec", ["scalar", "len1", "mixed", "pair", "object"])
    def test_01(self, spec):
        """`Bounds(0.0, 0.8)` keeps each side as a length-1 array, and SciPy spreads
        it across all of `x0`; so does a sequence holding one pair."""
        choices = {
            "scalar": sc.Bounds(0.0, 0.8),
            "len1": sc.Bounds([0.0], [0.8]),
            "mixed": sc.Bounds(0.0, [0.8] * 3),
            "pair": [(0.0, 0.8)],
            "object": rl.Bounds(0.0, 0.8),
        }
        got = rl.minimize(sc.rosen, [0.5] * 3, method=LBFGSB, jac=sc.rosen_der, bounds=choices[spec])
        want = rl.minimize(sc.rosen, [0.5] * 3, method=LBFGSB, jac=sc.rosen_der,
                           bounds=[(0.0, 0.8)] * 3)
        assert (got.nit, got.nfev, got.njev) == (want.nit, want.nfev, want.njev)
        assert np.array_equal(np.asarray(got.x), np.asarray(want.x))

    @pytest.mark.parametrize("args, kwargs", [
        ((), {}),
        ((0.0, 0.8), {}),
        (([0.0, 1.0], [2.0, 3.0]), {}),
        ((0.0, [0.8] * 3), {}),
        ((0.0, 1.0), {"keep_feasible": True}),
        (([0.0, 0.0], [1.0, 1.0]), {"keep_feasible": [True, False]}),
    ])
    def test_02(self, args, kwargs):
        """Including the repr, which is how the broadcast shape shows up."""
        assert repr(rl.Bounds(*args, **kwargs)) == repr(sc.Bounds(*args, **kwargs))

    @pytest.mark.parametrize("args, match", [
        ((([0.0] * 2), ([1.0] * 3)), "broadcastable"),
        (([], []), "non-empty"),
    ])
    def test_03(self, args, match):
        # Rejects what SciPy rejects
        with pytest.raises(ValueError, match=match):
            rl.Bounds(*args)
        with pytest.raises(ValueError, match=match):
            sc.Bounds(*args)

    def test_04(self):
        # Broadcasts and exposes arrays
        b = rl.Bounds(0.0, 0.8)
        assert np.array_equal(np.asarray(b.lb), [0.0])
        assert np.asarray(b.lb).dtype == np.float64
        assert np.asarray(b.keep_feasible).dtype == np.bool_
        wide = rl.Bounds(0.0, [0.8] * 3)
        assert len(np.asarray(wide.lb)) == 3 and len(np.asarray(wide.keep_feasible)) == 3

    def test_05(self):
        # Residual matches SciPy
        lo, hi = rl.Bounds([0.0, 1.0], [2.0, 3.0]).residual([0.5, 2.0])
        want_lo, want_hi = sc.Bounds([0.0, 1.0], [2.0, 3.0]).residual([0.5, 2.0])
        assert np.asarray(lo) == pytest.approx(want_lo, abs=abs_thresh, rel=rel_thresh)
        assert np.asarray(hi) == pytest.approx(want_hi, abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        # Residual rejects a length that cannot broadcast
        with pytest.raises(ValueError, match="does not broadcast"):
            rl.Bounds([0.0, 1.0], [2.0, 3.0]).residual([0.5, 1.0, 1.5])

    def test_07(self):
        """Frozen, like the result objects - build a new one instead."""
        b = rl.Bounds(0.0, 1.0)
        with pytest.raises(AttributeError):
            b.lb = [0.5]

    def test_08(self):
        # Default means unbounded
        res = rl.minimize(sc.rosen, [1.3, 0.7], jac=sc.rosen_der, bounds=rl.Bounds())
        assert res.success and np.asarray(res.x) == pytest.approx(1.0, abs=solver_abs_thresh, rel=solver_rel_thresh)

    @pytest.mark.parametrize("method", [NM, "Powell", LBFGSB])
    def test_09(self, method):
        # Object and pairs agree for every bounded method
        kwargs = {"jac": sc.rosen_der} if method == LBFGSB else {}
        by_object = rl.minimize(sc.rosen, [0.5] * 3, method=method,
                                bounds=rl.Bounds([0.0] * 3, [0.8] * 3), **kwargs)
        by_pairs = rl.minimize(sc.rosen, [0.5] * 3, method=method,
                               bounds=[(0.0, 0.8)] * 3, **kwargs)
        assert np.array_equal(np.asarray(by_object.x), np.asarray(by_pairs.x))
        assert by_object.nfev == by_pairs.nfev

#-----------------------------------------------------------------------------#
# ---- MINIMIZE WITHOUT NUMPY
#-----------------------------------------------------------------------------#
# NumPy is optional: with it absent, `minimize` must still run, hand callbacks
# and return plain lists, and accept everything SciPy does. Setting
# `sys.modules['numpy'] = None` makes every `import numpy` raise ImportError,
# which is what the Rust side sees on a machine without it; `monkeypatch`
# restores the real module afterwards, so the other tests are unaffected.
def shifted(x):
    """Index-only arithmetic, so it runs on a list; minimum 0 at (1, -2)."""
    return (x[0] - 1.0)**2 + (x[1] + 2.0)**2

def shifted_der(x):
    return [2.0 * (x[0] - 1.0), 2.0 * (x[1] + 2.0)]

def shifted_hess(x):
    return [[2.0, 0.0], [0.0, 2.0]]

def shifted_hessp(x, p):
    return [2.0 * p[0], 2.0 * p[1]]

def shifted_and_der(x):
    """`jac=True` form: value and gradient from one call."""
    return shifted(x), shifted_der(x)

def contains_itself(x):
    """A list holding itself: there is no number in it at any depth."""
    loop = []
    loop.append(loop)
    return loop

# One side fenced in, so the bounded methods actually stop at a bound.
BOX = [(0.0, 0.5), (None, None)]

# Every method `minimize` runs today, with each kind of input it accepts:
# no derivatives, finite-difference schemes, callables, and the options that
# take a matrix. `None` is the default choice, which depends on `bounds`.
RUNNABLE = [
    (NM, {}),
    (NM, {"bounds": BOX}),
    (NM, {"options": {"initial_simplex": [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]}}),
    ("Powell", {}),
    ("Powell", {"bounds": BOX}),
    ("Powell", {"options": {"direc": [[1.0, 1.0], [0.0, 1.0]]}}),
    ("CG", {}),
    ("CG", {"jac": "3-point"}),
    ("CG", {"jac": shifted_der}),
    ("BFGS", {}),
    ("BFGS", {"jac": "3-point"}),
    ("BFGS", {"jac": shifted_der}),
    ("BFGS", {"options": {"hess_inv0": [[2.0, 0.0], [0.0, 3.0]]}}),
    (NCG, {"jac": shifted_der}),
    (NCG, {"jac": shifted_der, "hess": shifted_hess}),
    (NCG, {"jac": shifted_der, "hessp": shifted_hessp}),
    (LBFGSB, {}),
    (LBFGSB, {"jac": "3-point"}),
    (LBFGSB, {"jac": shifted_der}),
    (LBFGSB, {"jac": shifted_der, "bounds": BOX}),
    (None, {}),
    (None, {"bounds": BOX}),
]

# Accepted by name, but not implemented yet.
NOT_IMPLEMENTED = ["TNC", "COBYLA", "COBYQA", "SLSQP", "trust-constr", "dogleg",
                   "trust-ncg", "trust-krylov", "trust-exact"]

@pytest.fixture
def no_numpy(monkeypatch):
    """A switch rather than an immediate block, so a test can make its
    reference run with NumPy first and then hide it."""
    return lambda: monkeypatch.setitem(sys.modules, "numpy", None)

def assert_same_run(got, want):
    """Lists in place of arrays change nothing in the arithmetic, so the run
    is the same one, to the last bit and the last evaluation."""
    assert got.x == [float(v) for v in want.x]
    assert (got.fun, got.nfev) == (want.fun, want.nfev)
    for key in ("nit", "njev", "nhev"):
        assert (key in got) == (key in want)
        if key in want:
            assert got[key] == want[key]

class Testminimize_without_numpy:
    def test_01(self, no_numpy):
        """The block works - otherwise every test below passes vacuously."""
        no_numpy()
        with pytest.raises(ImportError):
            import numpy  # noqa: F401
        seen = []
        res = rl.minimize(lambda x: seen.append(type(x)) or shifted(x), [0.0, 0.0], method=NM)
        assert set(seen) == {list}
        assert type(res.x) is list

    @pytest.mark.parametrize("method, kwargs", RUNNABLE)
    def test_02(self, no_numpy, method, kwargs):
        # Every runnable method gives the same run as with NumPy
        want = rl.minimize(shifted, [0.0, 0.0], method=method, **kwargs)
        no_numpy()
        got = rl.minimize(shifted, [0.0, 0.0], method=method, **kwargs)
        assert_same_run(got, want)

    @pytest.mark.parametrize("method", [NM, "Powell", "CG", "BFGS", LBFGSB])
    def test_03(self, no_numpy, method):
        # A lone number is a one-element `x0`, as `np.atleast_1d` makes it
        want = rl.minimize(lambda x: (x[0] - 3.0)**2, [1.0], method=method)
        no_numpy()
        got = rl.minimize(lambda x: (x[0] - 3.0)**2, 1.0, method=method)
        assert_same_run(got, want)

    @pytest.mark.parametrize("method", [NM, "Powell", "CG", "BFGS", LBFGSB])
    @pytest.mark.parametrize("wrap", [
        lambda f: [f],
        lambda f: (f,),
        lambda f: [[f]],
    ])
    def test_04(self, no_numpy, method, wrap):
        # A one-element objective value is unwrapped, as `np.asarray(f).item()` does
        want = rl.minimize(lambda x: (x[0] - 3.0)**2, [1.0], method=method)
        no_numpy()
        got = rl.minimize(lambda x: wrap((x[0] - 3.0)**2), [1.0], method=method)
        assert_same_run(got, want)

    @pytest.mark.parametrize("method", ["CG", "BFGS", NCG, LBFGSB])
    def test_05(self, no_numpy, method):
        # `jac=True`: the objective returns `(f, g)` with `g` a list
        want = rl.minimize(shifted_and_der, [0.0, 0.0], method=method, jac=True)
        no_numpy()
        got = rl.minimize(shifted_and_der, [0.0, 0.0], method=method, jac=True)
        assert_same_run(got, want)

    @pytest.mark.parametrize("method, kwargs, fields", [
        (NM, {}, ["final_simplex"]),
        ("Powell", {}, ["direc"]),
        ("CG", {"jac": shifted_der}, ["jac"]),
        ("BFGS", {"jac": shifted_der}, ["jac", "hess_inv"]),
        (NCG, {"jac": shifted_der, "hess": shifted_hess}, ["jac"]),
        (LBFGSB, {"jac": shifted_der}, ["jac"]),
    ])
    def test_06(self, no_numpy, method, kwargs, fields):
        """Every array-valued field comes back as a list (of lists), and the
        repr still renders."""
        no_numpy()
        res = rl.minimize(shifted, [0.0, 0.0], method=method, **kwargs)
        assert type(res.x) is list
        for key in fields:
            v = res[key]
            if key == "final_simplex":
                assert type(v[0]) is list and all(type(r) is list for r in v[0])
                assert type(v[1]) is list
            elif key in ("direc", "hess_inv"):
                assert type(v) is list and all(type(r) is list for r in v)
            else:
                assert type(v) is list
        assert "message" in repr(res)

    @pytest.mark.parametrize("method, kwargs", [
        (NM, {}),
        ("Powell", {}),
        ("CG", {}),
        ("BFGS", {}),
        (NCG, {"jac": shifted_der}),
    ])
    def test_07(self, no_numpy, method, kwargs):
        # `return_all` keeps every iterate as a list, ending at `x`
        no_numpy()
        res = rl.minimize(shifted, [0.0, 0.0], method=method,
                          options={"return_all": True}, **kwargs)
        assert res.allvecs and all(type(v) is list for v in res.allvecs)
        assert res.allvecs[-1] == res.x

    def test_08(self, no_numpy):
        # L-BFGS-B's inverse Hessian operator and `Bounds` hand back lists
        no_numpy()
        h = rl.minimize(shifted, [0.0, 0.0], method=LBFGSB, jac=shifted_der).hess_inv
        assert type(h.todense()) is list and type(h.matvec([1.0, 0.0])) is list
        b = rl.Bounds([0.0, 0.0], [1.0, 1.0], keep_feasible=True)
        assert (b.lb, b.ub, b.keep_feasible) == ([0.0, 0.0], [1.0, 1.0], [True, True])
        assert repr(b) == "Bounds([0.0, 0.0], [1.0, 1.0], keep_feasible=[True, True])"

    @pytest.mark.parametrize("method, kwargs", RUNNABLE)
    def test_09(self, no_numpy, method, kwargs):
        # Both callback conventions receive lists, for every runnable method
        no_numpy()
        legacy, modern = [], []
        rl.minimize(shifted, [0.0, 0.0], method=method,
                    callback=lambda xk: legacy.append(xk), **kwargs)
        def cb(intermediate_result):
            modern.append(intermediate_result.x)
        rl.minimize(shifted, [0.0, 0.0], method=method, callback=cb, **kwargs)
        assert legacy and all(type(xk) is list for xk in legacy)
        assert modern and all(type(xk) is list for xk in modern)

    @pytest.mark.parametrize("method, kwargs", RUNNABLE)
    def test_10(self, no_numpy, method, kwargs):
        # The callback gets a copy: changing it does not steer the minimizer
        want = rl.minimize(shifted, [0.0, 0.0], method=method, **kwargs)
        no_numpy()
        def vandal(x):
            f = shifted(x)
            x[0] = 1e300
            return f
        got = rl.minimize(vandal, [0.0, 0.0], method=method, **kwargs)
        assert_same_run(got, want)

    @pytest.mark.parametrize("method", NOT_IMPLEMENTED)
    def test_11(self, no_numpy, method):
        # Methods accepted by name but not built yet say so, NumPy or not
        no_numpy()
        with pytest.raises(NotImplementedError, match="not implemented yet"):
            rl.minimize(shifted, [0.0, 0.0], method=method)

    @pytest.mark.parametrize("x0, kwargs, exc, match", [
        ([1.0], {"fun": lambda x: [1.0, 2.0]}, ValueError, "must return a scalar"),
        ([1.0], {"fun": lambda x: "abc"}, ValueError, "must return a scalar"),
        ([1.0], {"fun": contains_itself}, ValueError, "must return a scalar"),
        ([0.0, 0.0], {"jac": lambda x: [1.0]}, ValueError, r"gradient must have shape \(2,\)"),
        ([0.0, 0.0], {"jac": lambda x: "abc"}, ValueError, "sequence of floats"),
        ([0.0, 0.0], {"method": NCG, "jac": shifted_der, "hess": lambda x: [[2.0, 0.0, 1.0]]},
         ValueError, r"\(2, 2\) matrix"),
        ([0.0, 0.0], {"method": NCG, "jac": shifted_der, "hess": lambda x: "abc"},
         ValueError, r"\(2, 2\) matrix"),
        ([0.0, 0.0], {"method": NCG, "jac": shifted_der, "hessp": lambda x, p: [1.0]},
         ValueError, r"must have shape \(2,\)"),
        ([[0.0, 0.0]], {}, ValueError, "only have one dimension"),
        ("ab", {}, ValueError, "one-dimensional sequence of floats"),
    ])
    def test_12(self, no_numpy, x0, kwargs, exc, match):
        # Bad input gets a clear ValueError, never a raw TypeError or a crash
        no_numpy()
        kwargs = {"fun": shifted, "method": "BFGS", **kwargs}
        with pytest.raises(exc, match=match):
            rl.minimize(x0=x0, **kwargs)
