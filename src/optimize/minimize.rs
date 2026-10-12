//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use crate::pyerr::{PMFError, PMFResult, PMFWarning};
use crate::optimize::bounds;
use crate::optimize::pycall::{objective, JacSpec, PyCallback, PyCtx};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::EPSILON;
use crate::optimize::bfgs::{minimize_bfgs, BfgsOptions};
use crate::optimize::cg::{minimize_cg, CgOptions};
use crate::optimize::lbfgsb::{minimize_lbfgsb, LbfgsbOptions};
use crate::optimize::linalg::Mat;
use crate::optimize::nelder_mead::{minimize_neldermead, NelderMeadOptions};
use crate::optimize::newton_cg::{minimize_newton_cg, NewtonCgOptions};
use crate::optimize::powell::{minimize_powell, PowellOptions};
use crate::optimize::objective::{Bounds, ScalarFunction};
use crate::optimize::results::OptimizeResult;

//-----------------------------------------------------------------------------#
// ---- MINIMIZATION OF A SCALAR FUNCTION OF ONE OR MORE VARIABLES
//-----------------------------------------------------------------------------#
// The dispatcher: validates the problem, resolves the method and its options,
// and hands a plain Rust closure to the chosen minimizer. Methods not yet
// implemented are still named, so asking for one gives a straight answer
// instead of an unknown-solver error.

// RUST
//-----------------------------------------------------------------------------#
/// Methods this module knows about. Nelder-Mead, Powell, BFGS, CG, Newton-CG
/// and L-BFGS-B run; the others are listed so that `method=` can tell
/// "not written yet" apart from "misspelled", which is the difference between
/// waiting and debugging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Method {
    NelderMead,
    Powell,
    Cg,
    Bfgs,
    NewtonCg,
    LBfgsB,
    Tnc,
    Cobyla,
    Cobyqa,
    Slsqp,
    TrustConstr,
    Dogleg,
    TrustNcg,
    TrustKrylov,
    TrustExact,
}

impl Method {
    fn parse(name: &str) -> Option<Self> {
        Some(match name.to_lowercase().as_str() {
            "nelder-mead" => Method::NelderMead,
            "powell" => Method::Powell,
            "cg" => Method::Cg,
            "bfgs" => Method::Bfgs,
            "newton-cg" => Method::NewtonCg,
            "l-bfgs-b" => Method::LBfgsB,
            "tnc" => Method::Tnc,
            "cobyla" => Method::Cobyla,
            "cobyqa" => Method::Cobyqa,
            "slsqp" => Method::Slsqp,
            "trust-constr" => Method::TrustConstr,
            "dogleg" => Method::Dogleg,
            "trust-ncg" => Method::TrustNcg,
            "trust-krylov" => Method::TrustKrylov,
            "trust-exact" => Method::TrustExact,
            _ => return None,
        })
    }

    /// Whether this module can run it yet.
    fn is_implemented(self) -> bool {
        matches!(
            self,
            Method::NelderMead | Method::Powell | Method::Bfgs | Method::Cg | Method::NewtonCg
                | Method::LBfgsB
        )
    }

    fn uses_hess(self) -> bool {
        matches!(
            self,
            Method::NewtonCg | Method::Dogleg | Method::TrustNcg | Method::TrustConstr
                | Method::TrustKrylov | Method::TrustExact
        )
    }

    fn uses_hessp(self) -> bool {
        matches!(
            self,
            Method::NewtonCg | Method::TrustNcg | Method::TrustConstr | Method::TrustKrylov
        )
    }

    fn uses_gradient(self) -> bool {
        !matches!(self, Method::NelderMead | Method::Powell | Method::Cobyla | Method::Cobyqa)
    }

    fn takes_bounds(self) -> bool {
        matches!(
            self,
            Method::NelderMead | Method::Powell | Method::LBfgsB | Method::Tnc
                | Method::Cobyla | Method::Cobyqa | Method::Slsqp | Method::TrustConstr
        )
    }
}

/// `x0` as a flat `Vec<f64>`, rejecting anything that is not one-dimensional.
fn parse_x0(py: Python<'_>, x0: &Bound<'_, PyAny>) -> PMFResult<Vec<f64>> {
    if let Ok(np) = py.import("numpy") {
        let arr: Bound<'_, PyAny> = np.getattr("atleast_1d")?.call1((np.getattr("asarray")?.call1((x0,))?,))?;
        if arr.getattr("ndim")?.extract::<usize>()? != 1 {
            return Err(PMFError::value("'x0' must only have one dimension."));
        }
        return Ok(arr.call_method1("astype", ("float64",))?.call_method0("tolist")?.extract()?);
    }
    // `np.atleast_1d` without NumPy: a lone number is a one-element `x0`.
    if let Ok(v) = x0.extract::<f64>() {
        return Ok(vec![v]);
    }
    x0.extract().map_err(|_| match x0.extract::<Vec<Vec<f64>>>() {
        Ok(_) => PMFError::value("'x0' must only have one dimension."),
        Err(_) => PMFError::value("'x0' must be a one-dimensional sequence of floats."),
    })
}

/// Pull one option out of the dict, leaving the dict itself untouched.
fn opt<'py, T>(options: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    match options.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract()?)),
        _ => Ok(None),
    }
}

/// A boolean option, read by Python's truth rules rather than by type, so
/// `disp=1` and `return_all=0` work exactly like `True` and `False`.
fn flag(options: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    match options.get_item(key)? {
        Some(v) => v.is_truthy(),
        None => Ok(false),
    }
}

/// Resolve the Nelder-Mead options, warning about any key it does not know.
/// It warns rather than raises, so that a typo does not lose a long run.
fn nelder_mead_options(
    py: Python<'_>, options: &Bound<'_, PyDict>, tol: Option<f64>,
) -> PyResult<(NelderMeadOptions, bool)> {
    const KNOWN: [&str; 8] =
        ["maxiter", "maxfev", "disp", "return_all", "initial_simplex", "xatol", "fatol", "adaptive"];
    let unknown: Vec<String> = options
        .keys()
        .iter()
        .map(|k| k.extract::<String>().unwrap_or_else(|_| k.to_string()))
        .filter(|k| !KNOWN.contains(&k.as_str()))
        .collect();
    if !unknown.is_empty() {
        PMFWarning::optimize(format!("Unknown solver options: {}", unknown.join(", "))).emit(py)?;
    }

    let mut o: NelderMeadOptions = NelderMeadOptions::default();
    // `tol` sets both tolerances, unless the caller named them explicitly.
    if let Some(t) = tol {
        o.xatol = t;
        o.fatol = t;
    }
    if let Some(v) = opt(options, "xatol")? { o.xatol = v; }
    if let Some(v) = opt(options, "fatol")? { o.fatol = v; }
    o.maxiter = opt(options, "maxiter")?;
    o.maxfev = opt(options, "maxfev")?;
    o.adaptive = flag(options, "adaptive")?;
    o.return_all = flag(options, "return_all")?;
    o.initial_simplex = opt(options, "initial_simplex")?;
    let disp: bool = flag(options, "disp")?;
    Ok((o, disp))
}

/// Warn about option keys the chosen method does not know.
fn warn_unknown(py: Python<'_>, options: &Bound<'_, PyDict>, known: &[&str]) -> PyResult<()> {
    let unknown: Vec<String> = options
        .keys()
        .iter()
        .map(|k| k.extract::<String>().unwrap_or_else(|_| k.to_string()))
        .filter(|k| !known.contains(&k.as_str()))
        .collect();
    if !unknown.is_empty() {
        PMFWarning::optimize(format!("Unknown solver options: {}", unknown.join(", "))).emit(py)?;
    }
    Ok(())
}

/// `eps` as a per-coordinate absolute step: a scalar broadcasts.
fn parse_eps(options: &Bound<'_, PyDict>, n: usize) -> PMFResult<Option<Vec<f64>>> {
    let Some(v) = options.get_item("eps")? else { return Ok(None) };
    if v.is_none() {
        return Ok(None);
    }
    if let Ok(scalar) = v.extract::<f64>() {
        return Ok(Some(vec![scalar; n]));
    }
    let eps: Vec<f64> = v.extract().map_err(|_| {
        PMFError::value("`eps` must be a float or a sequence of floats, one per variable.")
    })?;
    if eps.len() != n {
        return Err(PMFError::value(
            "`eps` must have one element per variable.",
        ));
    }
    Ok(Some(eps))
}

/// Options shared by BFGS and CG, plus the `disp` flag.
struct GradOptions {
    gtol: f64,
    norm: f64,
    maxiter: Option<usize>,
    c1: f64,
    c2: f64,
    return_all: bool,
    disp: bool,
    eps: Option<Vec<f64>>,
}

fn grad_options(
    py: Python<'_>, options: &Bound<'_, PyDict>, tol: Option<f64>, n: usize,
    known: &[&str], c2_default: f64,
) -> PMFResult<GradOptions> {
    warn_unknown(py, options, known)?;
    let o: GradOptions = GradOptions {
        gtol: opt(options, "gtol")?.or(tol).unwrap_or(1e-5),
        norm: opt(options, "norm")?.unwrap_or(f64::INFINITY),
        maxiter: opt(options, "maxiter")?,
        c1: opt(options, "c1")?.unwrap_or(1e-4),
        c2: opt(options, "c2")?.unwrap_or(c2_default),
        return_all: flag(options, "return_all")?,
        disp: flag(options, "disp")?,
        eps: parse_eps(options, n)?,
    };
    if !(0.0 < o.c1 && o.c1 < o.c2 && o.c2 < 1.0) {
        return Err(PMFError::value(
            "'c1' and 'c2' must satisfy '0 < c1 < c2 < 1'.",
        ));
    }
    Ok(o)
}

/// `disp` output for the methods that report whether or not the run succeeded:
/// the message, then the counts, ending with Hessian evaluations for the
/// methods that keep that count. A failure warns rather than prints, under the
/// category the method uses - `OptimizeWarning` for the gradient methods,
/// `RuntimeWarning` for Powell.
fn report(
    py: Python<'_>, res: &OptimizeResult, warning: fn(String) -> PMFWarning, gradients: bool,
) -> PyResult<()> {
    let print: Bound<'_, PyAny> = py.import("builtins")?.getattr("print")?;
    if res.is_success() {
        print.call1((&res.message,))?;
    } else {
        warning(res.message.clone()).emit(py)?;
    }
    print.call1((format!("         Current function value: {:.6}", res.fun),))?;
    print.call1((format!("         Iterations: {}", res.nit),))?;
    print.call1((format!("         Function evaluations: {}", res.nfev),))?;
    if gradients {
        print.call1((format!("         Gradient evaluations: {}", res.njev.unwrap_or(0)),))?;
    }
    if let Some(nhev) = res.nhev {
        print.call1((format!("         Hessian evaluations: {nhev}"),))?;
    }
    Ok(())
}

/// Resolve the Powell options, warning about any key it does not know.
fn powell_options(
    py: Python<'_>, options: &Bound<'_, PyDict>, tol: Option<f64>, n: usize,
) -> PMFResult<(PowellOptions, bool)> {
    const KNOWN: [&str; 8] =
        ["xtol", "ftol", "maxiter", "maxfev", "disp", "direc", "return_all", "bounds"];
    warn_unknown(py, options, &KNOWN)?;

    let mut o: PowellOptions = PowellOptions::default();
    if let Some(t) = tol {
        o.xtol = t;
        o.ftol = t;
    }
    if let Some(v) = opt(options, "xtol")? { o.xtol = v; }
    if let Some(v) = opt(options, "ftol")? { o.ftol = v; }
    o.maxiter = opt(options, "maxiter")?;
    o.maxfev = opt(options, "maxfev")?;
    o.return_all = flag(options, "return_all")?;
    if let Some(rows) = opt::<Vec<Vec<f64>>>(options, "direc")? {
        let direc: Mat = Mat::from_rows(rows)?;
        if direc.n != n {
            return Err(PMFError::value(
                "`direc` must have one row and column per variable.",
            ));
        }
        if !direc.is_full_rank() {
            PMFWarning::optimize("direc input is not full rank, some parameters may not be optimized")
                .emit(py)?;
        }
        o.direc = Some(direc);
    }
    let disp: bool = flag(options, "disp")?;
    Ok((o, disp))
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Minimization of a Scalar Function [minimize]
/// Minimizes a scalar function of one or more variables.
///
/// ## Arguments
/// * `fun` — The objective, `f(x, *args) -> float`, where `x` is a 1-D array.
/// * `x0` — Starting point, a 1-D sequence of length `n`.
/// * `args` — Extra arguments for `fun`. A tuple is unpacked; anything else is
///   passed as a single argument (default: `None`).
/// * `method` — Solver name, case-insensitive. `'Nelder-Mead'`, `'Powell'`,
///   `'BFGS'`, `'CG'`, `'Newton-CG'` and `'L-BFGS-B'` are available; any other
///   known name raises `NotImplementedError` (default: `None`, which selects
///   `'BFGS'`, or `'L-BFGS-B'` when bounds are given).
/// * `jac` — Gradient of `fun`, for the gradient methods: a callable
///   `g(x, *args) -> array`, `True` when `fun` returns `(f, g)`, or
///   `'2-point'` / `'3-point'` for finite differences with a step scaled by
///   `x`. With `None` the gradient is estimated by forward differences with
///   the flat absolute step `eps`. Newton-CG needs a real gradient and rejects
///   the finite-difference forms; Nelder-Mead and Powell ignore `jac` entirely
///   and warn if given one (default: `None`).
/// * `hess` — Hessian of `fun`, a callable `H(x, *args)` returning an
///   `(n, n)` array. Used by Newton-CG, which evaluates it once per iteration;
///   the other methods warn and ignore it (default: `None`).
/// * `hessp` — Hessian-vector product, a callable `Hp(x, p, *args)` returning
///   an array. Cheaper than `hess` for Newton-CG, which needs only products,
///   and used only when `hess` is absent. With neither, Newton-CG estimates
///   the products by differencing gradients (default: `None`).
/// * `bounds` — Box constraints: a sequence of `(min, max)` pairs, where `None`
///   means unbounded on that side, or an object with `lb` and `ub`. Supported
///   by Nelder-Mead, which clips its simplex to them; by Powell, which instead
///   shortens each line search so that nothing outside is ever evaluated; and
///   by L-BFGS-B, which walks the projected gradient to decide which bounds are
///   active and then minimizes over the rest. Those three also take `bounds`
///   with `jac` left to finite differences, where the probes are steered to
///   stay inside the box. Giving bounds to any other method warns and the
///   bounds are ignored. A variable fenced in at a single value (`min == max`)
///   is held there; if every variable is, there is nothing to minimize and the
///   result says so (default: `None`).
/// * `constraints` — Not supported yet; a non-empty value raises
///   `NotImplementedError` (default: `None`).
/// * `tol` — Shorthand that sets the method's tolerances: `xatol` and `fatol`
///   for Nelder-Mead, `xtol` and `ftol` for Powell, `gtol` for BFGS, CG and
///   L-BFGS-B, `xtol` for Newton-CG (default: `None`).
/// * `callback` — Called after each iteration, as `callback(xk)` or as
///   `callback(intermediate_result)` when that is the parameter's name.
///   Raising `StopIteration` inside it stops the run (default: `None`).
/// * `options` — Solver options, as a dict. Nelder-Mead accepts `maxiter`,
///   `maxfev`, `disp`, `return_all`, `initial_simplex`, `xatol`, `fatol` and
///   `adaptive`. Powell accepts `xtol`, `ftol`, `maxiter`, `maxfev`, `disp`,
///   `direc` and `return_all`. BFGS and CG accept `gtol`, `norm`, `eps`,
///   `maxiter`, `disp`, `return_all`, `c1` and `c2`; BFGS also takes `xrtol`
///   and `hess_inv0`. Newton-CG accepts `xtol`, `eps`, `maxiter`, `disp`, `return_all`, `c1`
///   and `c2`. L-BFGS-B accepts `maxcor`, `ftol`, `gtol`, `eps`, `maxfun`,
///   `maxiter` and `maxls`. An unrecognised key warns rather than raises
///   (default: `None`).
///
/// ## Returns
/// An `OptimizeResult`. `x` is the solution, `fun` its objective value, and
/// `success` says whether the method converged; see `OptimizeResult` for the
/// rest.
///
/// ## Examples
/// ```
/// >>> import numpy as np
/// >>> from rustylab.optimize import minimize
///
/// >>> def rosen(x):
/// ...    return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)
///
/// >>> res = minimize(rosen, [1.3, 0.7, 0.8], method='Nelder-Mead')
/// >>> res.success
/// True
/// >>> [round(float(v), 3) for v in res.x]
/// [1.0, 1.0, 1.0]
///
/// >>> res = minimize(rosen, [0.3, 0.3], method='Nelder-Mead',
/// ...                bounds=[(0.0, 0.5), (0.0, 0.5)])
/// >>> [round(float(v), 3) for v in res.x]
/// [0.5, 0.25]
/// 
/// >>> def rosen_der(x):
/// ...    g = np.zeros_like(x)
/// ...    g[:-1] = -400 * x[:-1] * (x[1:] - x[:-1]**2) - 2 * (1 - x[:-1])
/// ...    g[1:] += 200 * (x[1:] - x[:-1]**2)
/// ...    return g
///
/// >>> res = minimize(rosen, [1.3, 0.7, 0.8], method='BFGS', jac=rosen_der)
/// >>> res.success, res.nit < 40
/// (True, True)
/// >>> [round(float(v), 4) for v in res.x]
/// [1.0, 1.0, 1.0]
/// >>> res.hess_inv.shape
/// (3, 3)
/// 
/// >>> res = minimize(rosen, [0.5, 0.5, 0.5], jac=rosen_der,
/// ...                bounds=[(0.0, 0.8)] * 3)      # bounds select L-BFGS-B
/// >>> res.success
/// True
/// >>> [round(float(v), 4) for v in res.x]          # the first bound is active
/// [0.8, 0.6436, 0.4142]
///
/// >>> res = minimize(rosen, [0.0, 0.5], bounds=[(0.0, 0.0), (-2.0, 2.0)])
/// >>> float(res.x[0])                              # fenced in, so it stays
/// 0.0
/// 
/// >>> def rosen_hess(x):
/// ...     h = np.diag(-400 * x[:-1], 1) + np.diag(-400 * x[:-1], -1)
/// ...     d = np.zeros_like(x)
/// ...     d[:-1] = 1200 * x[:-1]**2 - 400 * x[1:] + 2
/// ...     d[-1] = 200
/// ...     d[1:-1] += 200
/// ...     return h + np.diag(d)
///
/// >>> res = minimize(rosen, [1.3, 0.7, 0.8], method='Newton-CG',
/// ...                jac=rosen_der, hess=rosen_hess)
/// >>> res.success and res.nhev == res.nit
/// True
/// >>> [round(float(v), 4) for v in res.x]
/// [1.0, 1.0, 1.0]
///
/// >>> res = minimize(rosen, [0.3, 0.3], method='Powell',
/// ...                bounds=[(0.0, 0.5), (0.0, 0.5)])
/// >>> res.success
/// True
/// >>> [round(float(v), 4) for v in res.x]
/// [0.5, 0.25]
/// >>> res.direc.shape
/// (2, 2)
/// 
/// >>> res = minimize(rosen, [1.3, 0.7, 0.8], method='L-BFGS-B', jac=rosen_der)
/// >>> res.success
/// True
/// >>> [round(float(v), 4) for v in res.x]
/// [1.0, 1.0, 1.0]
/// >>> res.hess_inv.shape          # kept as correction pairs, not a matrix
/// (3, 3)
/// ```
///
/// ## References
/// * [A Simplex Method for Function Minimization](https://doi.org/10.1093/comjnl/7.4.308)
/// * [Convergence Properties of the Nelder-Mead Simplex Method in Low Dimensions](https://doi.org/10.1137/S1052623496303470)
/// * [Implementing the Nelder-Mead Simplex Algorithm with Adaptive Parameters](https://doi.org/10.1007/s10589-010-9329-3)
/// * [An Efficient Method for Finding the Minimum of a Function of Several Variables Without Calculating Derivatives](https://doi.org/10.1093/comjnl/7.2.155)
/// * [Algorithms for Minimization without Derivatives](https://maths-people.anu.edu.au/~brent/pub/pub011.html)
/// * [Numerical Optimization, 2nd ed.: Algorithm 6.1 (BFGS), Chapter 5 (conjugate gradient), Algorithm 7.1 (Newton-CG), Algorithm 7.4 (L-BFGS)](https://doi.org/10.1007/978-0-387-40065-5)
/// * [Note sur la convergence de méthodes de directions conjuguées](https://doi.org/10.1051/m2an/196903R100351)
/// * [Global Convergence Properties of Conjugate Gradient Methods for Optimization](https://doi.org/10.1137/0802003)
/// * [Truncated-Newton Algorithms for Large-Scale Unconstrained Optimization](https://doi.org/10.1007/BF02592055)
/// * [Line Search Algorithms with Guaranteed Sufficient Decrease](https://doi.org/10.1145/192115.192132)
/// * [Updating Quasi-Newton Matrices with Limited Storage](https://doi.org/10.1090/S0025-5718-1980-0572855-7)
/// * [A Limited Memory Algorithm for Bound Constrained Optimization](https://doi.org/10.1137/0916069)
/// * [Algorithm 778: L-BFGS-B, Fortran Subroutines for Large-Scale Bound-Constrained Optimization](https://doi.org/10.1145/279232.279236)
/// * [Remark on "Algorithm 778: L-BFGS-B"](https://doi.org/10.1145/2049662.2049669)
#[pyfunction(name = "minimize")]
#[pyo3(signature = (
    fun,
    x0,
    args = None,
    method = None,
    jac = None,
    hess = None,
    hessp = None,
    bounds = None,
    constraints = None,
    tol = None,
    callback = None,
    options = None
))]
#[allow(clippy::too_many_arguments)]
pub fn minimize_py<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    x0: Bound<'py, PyAny>,
    args: Option<Bound<'py, PyAny>>,
    method: Option<Bound<'py, PyAny>>,
    jac: Option<Bound<'py, PyAny>>,
    hess: Option<Bound<'py, PyAny>>,
    hessp: Option<Bound<'py, PyAny>>,
    bounds: Option<Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    tol: Option<f64>,
    callback: Option<Bound<'py, PyAny>>,
    options: Option<Bound<'py, PyDict>>,
) -> PMFResult<OptimizeResult> {
    let x0: Vec<f64> = parse_x0(py, &x0)?;
    let n: usize = x0.len();
    if n == 0 {
        return Err(PMFError::value("'x0' must have at least one element."));
    }
    if !fun.is_callable() {
        return Err(PMFError::value("`fun` must be callable."));
    }

    // Method: the caller's spelling is kept for messages, so a warning quotes
    // the name exactly as it was typed.
    let bounded: bool = bounds.as_ref().is_some_and(|b| !b.is_none());
    let named: Option<String> = match &method {
        Some(m) if !m.is_none() => Some(
            m.cast::<PyString>()
                .map_err(|_| PMFError::not_implemented(
                    "A callable `method` is not supported yet; pass a method name.",
                ))?
                .to_str()?
                .to_owned(),
        ),
        _ => None,
    };
    let name: String = named.clone().unwrap_or_else(|| {
        if bounded { "L-BFGS-B".to_owned() } else { "BFGS".to_owned() }
    });
    let meth: Method = Method::parse(&name)
        .ok_or_else(|| PMFError::value(format!("Unknown solver {name}")))?;
    if !meth.is_implemented() {
        return Err(PMFError::not_implemented(format!(
            "method='{name}' is not implemented yet; the methods available today are \
             'Nelder-Mead', 'Powell', 'BFGS', 'CG', 'Newton-CG' and 'L-BFGS-B'."
        )));
    }

    if constraints.as_ref().is_some_and(|c| !c.is_none() && c.len().is_ok_and(|l| l > 0)) {
        return Err(PMFError::not_implemented(
            "Constrained minimization is not implemented yet.",
        ));
    }

    // Derivative information the chosen method cannot use.
    if !meth.uses_gradient() && jac.as_ref().is_some_and(|j| j.is_truthy().unwrap_or(false)) {
        PMFWarning::runtime(format!("Method {name} does not use gradient information (jac).")).emit(py)?;
    }
    if !meth.uses_hess() && hess.as_ref().is_some_and(|h| !h.is_none()) {
        PMFWarning::runtime(format!("Method {name} does not use Hessian information (hess).")).emit(py)?;
    }
    if !meth.uses_hessp() && hessp.as_ref().is_some_and(|h| !h.is_none()) {
        PMFWarning::runtime(format!("Method {name} does not use Hessian-vector product information (hessp)."))
            .emit(py)?;
    }
    if !meth.takes_bounds() && bounded {
        PMFWarning::runtime(format!("Method {name} cannot handle bounds.")).emit(py)?;
    }
    // L-BFGS-B keeps no iterate history, and says so in its own warning before
    // the unknown-option warning that follows. `options` is still the caller's
    // `Option` here, so an absent dict simply means the key was not given.
    let wants_all: bool = match options.as_ref() {
        Some(o) => o.get_item("return_all")?.is_some_and(|v| v.is_truthy().unwrap_or(false)),
        None => false,
    };
    if meth == Method::LBfgsB && wants_all {
        PMFWarning::runtime(format!("Method {name} does not support the return_all option.")).emit(py)?;
    }

    let box_bounds: Option<Bounds> = bounds::parse(bounds.as_ref(), n)?;
    if let Some(b) = &box_bounds {
        // The minimizer clips `x0` into the box; say so, rather than silently
        // solving a different problem from the one that was asked for. L-BFGS-B
        // is the exception: it clips without comment, because the warning comes
        // from the simplex and direction-set methods themselves rather than
        // from the dispatcher.
        if meth != Method::LBfgsB
            && x0.iter().enumerate().any(|(i, &v)| v < b.lb[i] || v > b.ub[i])
        {
            PMFWarning::optimize("Initial guess is not within the specified bounds").emit(py)?;
        }
    }

    let options: Bound<'_, PyDict> = match options {
        Some(o) => o,
        None => PyDict::new(py),
    };

    let ctx: PyCtx<'_> = PyCtx::new(py, args.as_ref());
    let cb: Option<PyCallback<'_>> = PyCallback::parse(py, callback.as_ref())?;

    // Every variable fenced in at a single value: there is nothing left to
    // minimize, so report the one point the bounds allow. This runs before the
    // options are validated, because the solver - and its unknown-option check
    // along with it - is never entered.
    if meth == Method::LBfgsB && box_bounds.as_ref().is_some_and(|b| b.lb == b.ub) {
        let b: &Bounds = box_bounds.as_ref().expect("just matched");
        let value: f64 = ctx.scalar(&fun, &b.lb);
        if let Some(err) = ctx.take_err() {
            return Err(err);
        }
        let mut res: OptimizeResult = OptimizeResult::new(
            b.lb.clone(), value, 0, 1, 0,
            "All independent variables were fixed by bounds.",
        );
        res.njev = Some(0);
        res.nhev = Some(0);
        res.equal_bounds_key_order();
        return Ok(res);
    }

    if meth == Method::NelderMead {
        let (nm_options, disp) = nelder_mead_options(py, &options, tol)?;
        if let Some(sim) = &nm_options.initial_simplex {
            if sim.len() != n + 1 || sim.iter().any(|r| r.len() != n) {
                return Err(PMFError::value(
                    "`initial_simplex` should be an array of shape (N+1,N) consistent with `x0`.",
                ));
            }
        }

        // The objective goes over as a plain closure; the first exception it
        // raises is stored and re-raised here, with its own type intact.
        let result: OptimizeResult = {
            let objective = |x: &[f64]| ctx.scalar(&fun, x);
            let callback = |x: &[f64], f: f64| cb.as_ref().is_some_and(|c| c.call(&ctx, x, f));
            minimize_neldermead(objective, &x0, box_bounds.as_ref(), &nm_options, callback)
        };
        if let Some(err) = ctx.take_err() {
            return Err(err);
        }

        if disp {
            if result.is_success() {
                let print: Bound<'_, PyAny> = py.import("builtins")?.getattr("print")?;
                print.call1((&result.message,))?;
                print.call1((format!("         Current function value: {:.6}", result.fun),))?;
                print.call1((format!("         Iterations: {}", result.nit),))?;
                print.call1((format!("         Function evaluations: {}", result.nfev),))?;
            } else {
                PMFWarning::runtime(result.message.clone()).emit(py)?;
            }
        }
        return Ok(result);
    }

    if meth == Method::Powell {
        let (po, disp) = powell_options(py, &options, tol, n)?;
        let result: OptimizeResult = {
            let objective = |x: &[f64]| ctx.scalar(&fun, x);
            let callback = |x: &[f64], f: f64| cb.as_ref().is_some_and(|c| c.call(&ctx, x, f));
            minimize_powell(objective, &x0, box_bounds.as_ref(), &po, callback)?
        };
        if let Some(err) = ctx.take_err() {
            return Err(err);
        }
        if disp {
            report(py, &result, PMFWarning::Runtime, false)?;
        }
        return Ok(result);
    }

    // ---- The gradient methods, BFGS, CG and Newton-CG.
    const BFGS_KEYS: [&str; 10] =
        ["gtol", "norm", "eps", "maxiter", "disp", "return_all", "xrtol", "c1", "c2", "hess_inv0"];
    const CG_KEYS: [&str; 8] = ["gtol", "norm", "eps", "maxiter", "disp", "return_all", "c1", "c2"];
    const NCG_KEYS: [&str; 7] = ["xtol", "eps", "maxiter", "disp", "return_all", "c1", "c2"];
    // No `disp`: L-BFGS-B has no progress report to print, so passing it warns
    // rather than being silently ignored.
    const LBFGSB_KEYS: [&str; 7] = ["maxcor", "ftol", "gtol", "eps", "maxfun", "maxiter", "maxls"];
    let (known, c2_default) = match meth {
        Method::Bfgs => (&BFGS_KEYS[..], 0.9),
        Method::NewtonCg => (&NCG_KEYS[..], 0.9),
        Method::LBfgsB => (&LBFGSB_KEYS[..], 0.9),
        _ => (&CG_KEYS[..], 0.4),
    };
    // `tol` means `gtol` to the quasi-Newton methods and `xtol` to Newton-CG,
    // so it is only folded in for the former.
    let g: GradOptions = grad_options(py, &options, (meth != Method::NewtonCg).then_some(tol).flatten(),
                         n, known, c2_default)?;

    let hess_inv0: Option<Mat> = match options.get_item("hess_inv0")? {
        Some(v) if !v.is_none() => {
            let rows: Vec<Vec<f64>> = v.extract().map_err(|_| {
                PMFError::value("'hess_inv0' must be a square matrix.")
            })?;
            let m = Mat::from_rows(rows)?;
            if m.n != n {
                return Err(PMFError::value(
                    "'hess_inv0' must have one row and column per variable.",
                ));
            }
            if !m.is_positive_definite() {
                return Err(PMFError::value("'hess_inv0' matrix isn't positive definite."));
            }
            Some(m)
        }
        _ => None,
    };

    // A flat absolute step applies only when no `jac` was named at all; asking
    // for '2-point' or '3-point' selects the step scaled by `x` instead.
    let jac_given: bool = jac.as_ref().is_some_and(|j: &Bound<'_, PyAny>| !j.is_none() && j.is_truthy().unwrap_or(true));
    if meth == Method::NewtonCg {
        // Newton-CG differences gradients to get Hessian products, so a
        // finite-difference gradient would be a difference of differences.
        let usable: bool = jac.as_ref().is_some_and(|j: &Bound<'_, PyAny>| {
            j.is_callable() || matches!(j.extract::<bool>(), Ok(true))
        });
        if !usable {
            return Err(PMFError::value("Jacobian is required for Newton-CG method"));
        }
        for (obj, what) in [(&hess, "hess"), (&hessp, "hessp")] {
            if obj.as_ref().is_some_and(|o: &Bound<'_, PyAny>| !o.is_none() && !o.is_callable()) {
                return Err(PMFError::not_implemented(format!(
                    "A finite-difference `{what}` is not supported yet; pass a callable, or \
                     leave it out to have Hessian-vector products estimated from gradients."
                )));
            }
        }
    }
    // A gradient the caller supplies, either as a callable or as `jac=True`.
    // Anything else means finite differences, which is what decides whether a
    // pinned variable can be differentiated at all.
    let jac_usable: bool = jac
        .as_ref()
        .is_some_and(|j: &Bound<'_, PyAny>| j.is_callable() || matches!(j.extract::<bool>(), Ok(true)));
    let jac_spec: JacSpec<'_> = JacSpec::parse(jac.as_ref())?;
    let (f_closure, grad_spec) = objective(&ctx, &fun, jac_spec);
    // The box goes to the objective as well as to the minimizer: a
    // finite-difference probe has to stay inside it, or the gradient is taken
    // from points the caller said were invalid.
    let mut sf: ScalarFunction<Box<dyn FnMut(&[f64]) -> f64>, Box<dyn FnMut(&[f64], &mut Vec<f64>)>> = ScalarFunction::new(f_closure, grad_spec, n, box_bounds.clone());
    if !jac_given {
        let default: f64 = if meth == Method::LBfgsB { 1e-8 } else { EPSILON.sqrt() };
        sf = sf.with_abs_step(g.eps.clone().unwrap_or_else(|| vec![default; n]));
    }

    let result: OptimizeResult = {
        let mut on_iteration =
            |x: &[f64], f: f64| cb.as_ref().is_some_and(|c| c.call(&ctx, x, f));
        match meth {
            Method::Bfgs => {
                let opts: BfgsOptions = BfgsOptions {
                    gtol: g.gtol,
                    norm: g.norm,
                    maxiter: g.maxiter,
                    xrtol: opt(&options, "xrtol")?.unwrap_or(0.0),
                    c1: g.c1,
                    c2: g.c2,
                    hess_inv0,
                    return_all: g.return_all,
                };
                minimize_bfgs(&mut sf, &x0, &opts, &mut on_iteration)?
            }
            Method::LBfgsB => {
                let d: LbfgsbOptions = LbfgsbOptions::default();
                let opts: LbfgsbOptions = LbfgsbOptions {
                    maxcor: opt(&options, "maxcor")?.unwrap_or(d.maxcor),
                    ftol: opt(&options, "ftol")?.unwrap_or(d.ftol),
                    gtol: opt(&options, "gtol")?.or(tol).unwrap_or(d.gtol),
                    maxfun: opt(&options, "maxfun")?.unwrap_or(d.maxfun),
                    maxiter: g.maxiter.unwrap_or(d.maxiter),
                    maxls: opt(&options, "maxls")?.unwrap_or(d.maxls),
                };
                if opts.maxls == 0 {
                    return Err(PMFError::value("maxls must be positive."));
                }
                let box_: Bounds = box_bounds.clone().unwrap_or_else(|| Bounds::unbounded(n));
                let mut res: OptimizeResult = minimize_lbfgsb(&mut sf, &x0, &box_, &opts, &mut on_iteration);
                // A finite-difference gradient has no room to probe a variable
                // fenced in at one value, so nothing was measured along it: its
                // derivative is reported as unknown rather than as zero, and
                // the inverse Hessian - which never saw that direction either -
                // is reported as unknown too.
                if !jac_usable {
                    let pinned: Vec<usize> =
                        (0..n).filter(|&i| box_.lb[i] == box_.ub[i]).collect();
                    if !pinned.is_empty() {
                        if let Some(j) = res.jac.as_mut() {
                            pinned.iter().for_each(|&i| j[i] = f64::NAN);
                        }
                        res.hess_inv = None;
                        res.hess_inv_unknown = true;
                    }
                }
                res
            }
            Method::NewtonCg => {
                let mut opts: NewtonCgOptions = NewtonCgOptions::default();
                opts.xtol = opt(&options, "xtol")?.or(tol).unwrap_or(1e-5);
                opts.maxiter = g.maxiter;
                opts.c1 = g.c1;
                opts.c2 = g.c2;
                opts.return_all = g.return_all;
                opts.eps = g.eps.clone();
                // Both are read through the same context, so the first error
                // either one raises still reaches the caller unchanged.
                let hess_fn: Option<&Bound<'_, PyAny>> = hess.as_ref().filter(|h| !h.is_none());
                let hessp_fn: Option<&Bound<'_, PyAny>> = hessp.as_ref().filter(|h| !h.is_none());
                let ctx: &PyCtx<'_> = &ctx;
                let mut hess_cl = hess_fn.map(|h| move |x: &[f64], out: &mut Mat| {
                    ctx.matrix_into(h, x, out)
                });
                let mut hessp_cl = hessp_fn.map(|h| move |x: &[f64], p: &[f64], out: &mut Vec<f64>| {
                    ctx.hess_prod_into(h, x, p, out)
                });
                minimize_newton_cg(
                    &mut sf, &x0,
                    hess_cl.as_mut().map(|h| h as _),
                    hessp_cl.as_mut().map(|h| h as _),
                    &opts, &mut on_iteration,
                )?
            }
            _ => {
                let opts: CgOptions = CgOptions {
                    gtol: g.gtol,
                    norm: g.norm,
                    maxiter: g.maxiter,
                    c1: g.c1,
                    c2: g.c2,
                    return_all: g.return_all,
                };
                minimize_cg(&mut sf, &x0, &opts, &mut on_iteration)
            }
        }
    };
    if let Some(err) = ctx.take_err() {
        return Err(err);
    }

    if g.disp {
        report(py, &result, PMFWarning::Optimize, true)?;
    }
    Ok(result)
}
