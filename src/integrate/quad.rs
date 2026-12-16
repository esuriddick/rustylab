//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyTuple};
use crate::pyerr::{PMFError, PMFResult, PMFWarning};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::integrate::adaptive::{extrapolating, Adaptive, Tolerance};
use crate::integrate::arrays::int_array;
use crate::integrate::callback::{extra_args, Callback, ErrSlot, Part};
use crate::integrate::qk::kronrod;
use crate::integrate::rules::{gk15, gk21};
use crate::integrate::weighted::{qawc, qawf, qawo, qaws, Alg, Fourier, MomentCache, Trig};
use crate::optimize::pycall::{to_array, to_matrix};

//-----------------------------------------------------------------------------#
// ---- OPTIONS
//-----------------------------------------------------------------------------#
// One `quad` call's options, validated once, so that `quad`, `nquad`,
// `dblquad` and `tplquad` all check them the same way.

// RUST
//-----------------------------------------------------------------------------#
/// The weight function `quad` integrates against.
#[derive(Debug, Clone, Copy)]
pub enum Weight {
    Cos(f64),
    Sin(f64),
    Alg(Alg, f64, f64),
    Cauchy(f64),
}

/// Validated options of one `quad` call.
#[derive(Debug, Clone)]
pub struct QuadOpts {
    pub epsabs: f64,
    pub epsrel: f64,
    pub limit: usize,
    pub points: Option<Vec<f64>>,
    pub weight: Option<Weight>,
    pub wopts: Option<Vec<[f64; 25]>>,
    pub maxp1: usize,
    pub limlst: usize,
}

impl Default for QuadOpts {
    fn default() -> Self {
        Self {
            epsabs: 1.49e-8, epsrel: 1.49e-8, limit: 50, points: None, weight: None,
            wopts: None, maxp1: 50, limlst: 50,
        }
    }
}

impl QuadOpts {
    fn tolerance(&self) -> Tolerance {
        Tolerance { epsabs: self.epsabs, epsrel: self.epsrel, limit: self.limit }
    }
}

/// Check the tolerances: with no absolute tolerance, the relative one must be
/// reachable.
pub fn check_eps(epsabs: f64, epsrel: f64) -> PMFResult<()> {
    if epsabs <= 0.0 && epsrel < (50.0 * f64::EPSILON).max(5e-29) {
        return Err(PMFError::value(
            "When epsabs <= 0, epsrel must exceed both 5e-29 and 50 times the machine epsilon.",
        ));
    }
    Ok(())
}

/// `points` as break points: one number or a sequence of them.
fn read_points(points: &Bound<'_, PyAny>) -> PMFResult<Vec<f64>> {
    if let Ok(x) = points.extract::<f64>() {
        return Ok(vec![x]);
    }
    points.extract::<Vec<f64>>()
        .map_err(|_| PMFError::type_error("points must be a number or a sequence of numbers."))
}

/// Validate one call's options. `points` together with a weight is ignored
/// with a warning, as the weighted integrators take no break points.
#[allow(clippy::too_many_arguments)]
pub fn parse_opts(
    py: Python<'_>, epsabs: f64, epsrel: f64, limit: i64, points: Option<&Bound<'_, PyAny>>,
    weight: Option<&str>, wvar: Option<&Bound<'_, PyAny>>, wopts: Option<&Bound<'_, PyAny>>,
    maxp1: i64, limlst: i64,
) -> PMFResult<QuadOpts> {
    if limit < 1 {
        return Err(PMFError::value("limit must be at least 1: there must be at least one subinterval."));
    }
    check_eps(epsabs, epsrel)?;
    let points: Option<Vec<f64>> = match points {
        Some(p) if !p.is_none() => Some(read_points(p)?),
        _ => None,
    };
    let weight: Option<Weight> = match weight {
        None => None,
        Some(name) => {
            let wvar: &Bound<'_, PyAny> = match wvar {
                Some(w) if !w.is_none() => w,
                _ => return Err(PMFError::type_error(format!("wvar is required with weight='{name}'."))),
            };
            let scalar = || -> PMFResult<f64> {
                wvar.extract::<f64>().map_err(|_| PMFError::type_error(format!(
                    "wvar must be a number with weight='{name}'."
                )))
            };
            let pair = |kind: Alg| -> PMFResult<Weight> {
                let ab: Vec<f64> = wvar.extract::<Vec<f64>>().ok().filter(|v: &Vec<f64>| v.len() == 2)
                    .ok_or_else(|| PMFError::type_error(format!(
                        "wvar must be a pair (alpha, beta) with weight='{name}'."
                    )))?;
                if !(ab[0] > -1.0 && ab[1] > -1.0) {
                    return Err(PMFError::value("alpha and beta in wvar must both be greater than -1."));
                }
                Ok(Weight::Alg(kind, ab[0], ab[1]))
            };
            Some(match name {
                "cos" => Weight::Cos(scalar()?),
                "sin" => Weight::Sin(scalar()?),
                "alg" => pair(Alg::Plain)?,
                "alg-loga" => pair(Alg::LogA)?,
                "alg-logb" => pair(Alg::LogB)?,
                "alg-log" => pair(Alg::LogAB)?,
                "cauchy" => Weight::Cauchy(scalar()?),
                other => return Err(PMFError::value(format!(
                    "Unknown weight '{other}': expected 'cos', 'sin', 'alg', 'alg-loga', \
                     'alg-logb', 'alg-log' or 'cauchy'."
                ))),
            })
        }
    };
    if matches!(weight, Some(Weight::Cos(_) | Weight::Sin(_))) && maxp1 < 1 {
        return Err(PMFError::value("maxp1 must be at least 1."));
    }
    let points: Option<Vec<f64>> = if weight.is_some() && points.is_some() {
        PMFWarning::integration("points is ignored when a weight is given.").emit(py)?;
        None
    } else {
        points
    };
    if let Some(p) = &points
        && p.len() >= limit as usize
    {
        return Err(PMFError::value(format!(
            "The number of break points ({}) must be less than limit ({limit}).", p.len()
        )));
    }
    let wopts: Option<Vec<[f64; 25]>> = match wopts {
        Some(w) if !w.is_none() => Some(read_wopts(w)?),
        _ => None,
    };
    Ok(QuadOpts {
        epsabs, epsrel, limit: limit as usize, points, weight, wopts,
        maxp1: maxp1.max(1) as usize, limlst: limlst.max(0) as usize,
    })
}

/// `wopts = (momcom, chebmo)`: the moments of an earlier oscillatory run,
/// `chebmo` of shape `(25, maxp1)`, of which the first `momcom` depths count.
fn read_wopts(w: &Bound<'_, PyAny>) -> PMFResult<Vec<[f64; 25]>> {
    let bad = || PMFError::type_error("wopts must be a pair (momcom, chebmo), with chebmo of shape (25, maxp1).");
    let (momcom, chebmo): (i64, Bound<'_, PyAny>) = w.extract().map_err(|_| bad())?;
    let rows: Vec<Vec<f64>> = chebmo.extract().map_err(|_| bad())?;
    if rows.len() != 25 {
        return Err(bad());
    }
    let depth: usize = rows[0].len();
    if rows.iter().any(|r: &Vec<f64>| r.len() != depth) {
        return Err(bad());
    }
    let momcom: usize = (momcom.max(0) as usize).min(depth);
    Ok((0..momcom).map(|level: usize| std::array::from_fn(|k: usize| rows[k][level])).collect())
}

//-----------------------------------------------------------------------------#
// ---- DISPATCH
//-----------------------------------------------------------------------------#
// Which integrator a call needs follows from its limits and its weight: a
// finite range with or without break points, an infinite one mapped onto
// (0, 1], or one of the weighted integrators. Reversed limits are integrated
// the right way round and the sign flipped.

// RUST
//-----------------------------------------------------------------------------#
/// What a run leaves behind for `full_output`.
pub enum Info {
    /// `a == b`: nothing was evaluated.
    Empty,
    Basic(Adaptive),
    Points(Adaptive, Vec<f64>),
    Oscillatory(Adaptive, MomentCache),
    Fourier(Fourier),
}

/// One finished integration.
pub struct Outcome {
    pub result: f64,
    pub abserr: f64,
    pub ier: i32,
    pub info: Info,
}

impl Outcome {
    fn from_adaptive(run: Adaptive, sign: f64, wrap: impl FnOnce(Adaptive) -> Info) -> Self {
        Self { result: sign * run.result, abserr: run.abserr, ier: run.ier, info: wrap(run) }
    }
}

/// Which way an infinite range runs.
#[derive(Debug, Clone, Copy)]
enum Infinite {
    /// `[bound, ∞)`
    Upper(f64),
    /// `(-∞, bound]`
    Lower(f64),
    /// `(-∞, ∞)`
    Both,
}

/// `∫ f` over an infinite range, mapped onto `t ∈ (0, 1]` by
/// `x = bound ± (1 - t)/t` and integrated with the 15-point rule.
fn infinite<F>(f: &mut F, range: Infinite, tol: &Tolerance, abort: &dyn Fn() -> bool) -> Adaptive
where
    F: FnMut(f64) -> f64,
{
    let mut g = |t: f64| -> f64 {
        let u: f64 = (1.0 - t) / t;
        let v: f64 = match range {
            Infinite::Upper(bound) => f(bound + u),
            Infinite::Lower(bound) => f(bound - u),
            Infinite::Both => f(u) + f(-u),
        };
        v / (t * t)
    };
    extrapolating(|lo: f64, hi: f64, _| kronrod(gk15(), &mut g, lo, hi), &[0.0, 1.0], tol, abort)
}

/// `∫ f` over `[a, b]` as `opts` asks.
pub fn integrate<F>(f: &mut F, a: f64, b: f64, opts: &QuadOpts, abort: &dyn Fn() -> bool) -> PMFResult<Outcome>
where
    F: FnMut(f64) -> f64,
{
    if a.is_nan() || b.is_nan() {
        return Err(PMFError::value("The integration limits must not be NaN."));
    }
    if a == b {
        return Ok(Outcome { result: 0.0, abserr: 0.0, ier: 0, info: Info::Empty });
    }
    let (lo, hi, sign): (f64, f64, f64) = if a > b { (b, a, -1.0) } else { (a, b, 1.0) };
    let finite: bool = lo.is_finite() && hi.is_finite();
    let range: Infinite = match (lo.is_finite(), hi.is_finite()) {
        (true, _) => Infinite::Upper(lo),
        (false, true) => Infinite::Lower(hi),
        (false, false) => Infinite::Both,
    };
    let tol: Tolerance = opts.tolerance();
    let Some(weight) = opts.weight else {
        if let Some(points) = &opts.points {
            if !finite {
                return Err(PMFError::value("Break points cannot be used with an infinite integration limit."));
            }
            let mut inner: Vec<f64> = points.iter().copied().filter(|&p: &f64| p > lo && p < hi).collect();
            inner.sort_by(f64::total_cmp);
            inner.dedup();
            let mut edges: Vec<f64> = Vec::with_capacity(inner.len() + 2);
            edges.push(lo);
            edges.extend(inner);
            edges.push(hi);
            let run: Adaptive = extrapolating(|x: f64, y: f64, _| kronrod(gk21(), f, x, y), &edges, &tol, abort);
            return Ok(Outcome::from_adaptive(run, sign, |r: Adaptive| Info::Points(r, edges)));
        }
        let run: Adaptive = if finite {
            extrapolating(|x: f64, y: f64, _| kronrod(gk21(), f, x, y), &[lo, hi], &tol, abort)
        } else {
            infinite(f, range, &tol, abort)
        };
        return Ok(Outcome::from_adaptive(run, sign, Info::Basic));
    };
    match weight {
        Weight::Cos(omega) | Weight::Sin(omega) => {
            let trig: Trig = if matches!(weight, Weight::Cos(_)) { Trig::Cos } else { Trig::Sin };
            // sin(-ωx) = -sin(ωx); cos is even
            let sign: f64 = if trig == Trig::Sin && omega < 0.0 { -sign } else { sign };
            let omega: f64 = omega.abs();
            if finite {
                let mut cache: MomentCache = MomentCache::new(opts.maxp1);
                if let Some(rows) = &opts.wopts {
                    cache.preload(rows);
                }
                let run: Adaptive = qawo(f, lo, hi, omega, trig, &tol, &mut cache, abort);
                return Ok(Outcome::from_adaptive(run, sign, |r: Adaptive| Info::Oscillatory(r, cache)));
            }
            let (Infinite::Upper(start) | Infinite::Lower(start)) = range else {
                return Err(PMFError::value("A cos or sin weight cannot be integrated from -inf to inf."));
            };
            if opts.epsabs <= 0.0 {
                return Err(PMFError::value("A cos or sin weight over an infinite range needs epsabs > 0."));
            }
            if opts.limlst < 3 {
                return Err(PMFError::value("limlst must be at least 3."));
            }
            // (-∞, b] becomes [-b, ∞) under x = -u, which flips sin's sign
            let lower: bool = matches!(range, Infinite::Lower(_));
            let sign: f64 = if lower && trig == Trig::Sin { -sign } else { sign };
            let a0: f64 = if lower { -start } else { start };
            let mut g = |u: f64| -> f64 { if lower { f(-u) } else { f(u) } };
            if omega == 0.0 {
                if trig == Trig::Sin {
                    return Ok(Outcome { result: 0.0, abserr: 0.0, ier: 0, info: Info::Basic(empty_run()) });
                }
                let run: Adaptive = infinite(&mut g, Infinite::Upper(a0), &tol, abort);
                return Ok(Outcome::from_adaptive(run, sign, Info::Basic));
            }
            let run: Fourier = qawf(&mut g, a0, omega, trig, opts.epsabs, opts.limlst, opts.limit, opts.maxp1, abort);
            Ok(Outcome { result: sign * run.result, abserr: run.abserr, ier: run.ier, info: Info::Fourier(run) })
        }
        Weight::Alg(kind, alpha, beta) => {
            if !finite {
                return Err(PMFError::value("An algebraic weight cannot be integrated over an infinite range."));
            }
            if opts.limit < 2 {
                return Err(PMFError::value("limit must be at least 2 with an algebraic weight."));
            }
            let run: Adaptive = qaws(f, lo, hi, alpha, beta, kind, &tol, abort);
            Ok(Outcome::from_adaptive(run, sign, Info::Basic))
        }
        Weight::Cauchy(c) => {
            if !finite {
                return Err(PMFError::value("A Cauchy weight cannot be integrated over an infinite range."));
            }
            if c == lo || c == hi {
                return Err(PMFError::value("wvar must not equal either integration limit with a Cauchy weight."));
            }
            let run: Adaptive = qawc(f, lo, hi, c, &tol, abort);
            Ok(Outcome::from_adaptive(run, sign, Info::Basic))
        }
    }
}

fn empty_run() -> Adaptive {
    Adaptive { result: 0.0, abserr: 0.0, ier: 0, intervals: vec![], ndin: vec![] }
}

/// What status `ier` means, in words.
pub fn message(outcome: &Outcome, opts: &QuadOpts) -> String {
    if matches!(outcome.info, Info::Fourier(_)) {
        match outcome.ier {
            1 => return format!(
                "The maximum number of cycles ({}) was used without reaching the requested accuracy. \
                 infodict['ierlst'] holds the status of each cycle; explain says what each code means.",
                opts.limlst
            ),
            4 => return "The extrapolation over the contributions of the cycles did not converge to the \
                         requested accuracy; the result is the best estimate found."
                .to_owned(),
            7 => return "The integrand behaves badly within one or more cycles. infodict['ierlst'] holds \
                         the status of each cycle; explain says what each code means."
                .to_owned(),
            _ => {}
        }
    }
    match outcome.ier {
        0 => "The requested accuracy was reached.".to_owned(),
        1 => format!(
            "The maximum number of subdivisions ({}) was reached without meeting the requested accuracy. \
             If a larger limit does not help, look for a singularity or discontinuity in the integrand: \
             pass its location in points, or split the range at it and integrate the pieces separately.",
            opts.limit
        ),
        2 => "Roundoff error prevents the requested accuracy from being reached; \
              the error estimate may understate the true error."
            .to_owned(),
        3 => "The integrand behaves extremely badly at some point of the range: \
              a subinterval became too small to bisect further."
            .to_owned(),
        4 => "The extrapolation used to accelerate convergence did not converge; roundoff in the \
              extrapolation table prevents the requested accuracy. The result is the best estimate found."
            .to_owned(),
        5 => "The integral is probably divergent, or converges too slowly to be computed.".to_owned(),
        other => format!("Unknown status {other}."),
    }
}

/// What each per-cycle status in `ierlst` means.
fn explain(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d: Bound<'_, PyDict> = PyDict::new(py);
    d.set_item(1, "The cycle used the maximum number of subdivisions (limit).")?;
    d.set_item(2, "Roundoff error prevented the cycle from reaching its accuracy.")?;
    d.set_item(3, "The integrand behaves extremely badly within the cycle.")?;
    d.set_item(4, "The extrapolation within the cycle did not converge.")?;
    d.set_item(5, "The integral over the cycle is probably divergent or converges too slowly.")?;
    Ok(d)
}

/// The run's subintervals as `quad` reports them, in arrays of length `limit`
/// padded with zeros: `alist`, `blist`, `rlist`, `elist`, and `iord`, the
/// indices by decreasing error.
fn interval_arrays(py: Python<'_>, d: &Bound<'_, PyDict>, run: Option<&Adaptive>, limit: usize) -> PyResult<()> {
    let mut alist: Vec<f64> = vec![0.0; limit];
    let mut blist: Vec<f64> = vec![0.0; limit];
    let mut rlist: Vec<f64> = vec![0.0; limit];
    let mut elist: Vec<f64> = vec![0.0; limit];
    let mut iord: Vec<i32> = vec![0; limit];
    let mut last: usize = 0;
    if let Some(run) = run {
        last = run.intervals.len().min(limit);
        for (i, iv) in run.intervals.iter().take(limit).enumerate() {
            alist[i] = iv.a;
            blist[i] = iv.b;
            rlist[i] = iv.result;
            elist[i] = iv.error;
        }
        for (slot, idx) in iord.iter_mut().zip(run.order()) {
            *slot = idx as i32;
        }
    }
    d.set_item("last", last)?;
    d.set_item("iord", int_array(py, &iord)?)?;
    d.set_item("alist", to_array(py, &alist)?)?;
    d.set_item("blist", to_array(py, &blist)?)?;
    d.set_item("rlist", to_array(py, &rlist)?)?;
    d.set_item("elist", to_array(py, &elist)?)?;
    Ok(())
}

/// The `infodict` of one run.
pub fn infodict<'py>(py: Python<'py>, outcome: &Outcome, opts: &QuadOpts, neval: usize) -> PyResult<Bound<'py, PyDict>> {
    let d: Bound<'py, PyDict> = PyDict::new(py);
    d.set_item("neval", neval)?;
    match &outcome.info {
        Info::Empty => interval_arrays(py, &d, None, opts.limit)?,
        Info::Basic(run) => interval_arrays(py, &d, Some(run), opts.limit)?,
        Info::Points(run, pts) => {
            interval_arrays(py, &d, Some(run), opts.limit)?;
            let mut level: Vec<i32> = vec![0; opts.limit];
            for (slot, iv) in level.iter_mut().zip(&run.intervals) {
                *slot = iv.level as i32;
            }
            let mut ndin: Vec<i32> = vec![0; pts.len()];
            for (slot, &flag) in ndin.iter_mut().zip(&run.ndin) {
                *slot = flag as i32;
            }
            d.set_item("pts", to_array(py, pts)?)?;
            d.set_item("level", int_array(py, &level)?)?;
            d.set_item("ndin", int_array(py, &ndin)?)?;
        }
        Info::Oscillatory(run, cache) => {
            interval_arrays(py, &d, Some(run), opts.limit)?;
            let mut nnlog: Vec<i32> = vec![0; opts.limit];
            for (slot, iv) in nnlog.iter_mut().zip(&run.intervals) {
                *slot = iv.level as i32;
            }
            let depth: usize = cache.levels.len();
            let rows: Vec<Vec<f64>> = (0..25).map(|k: usize| {
                (0..depth).map(|level: usize| cache.levels[level].map_or(0.0, |m: [f64; 25]| m[k])).collect()
            }).collect();
            d.set_item("nnlog", int_array(py, &nnlog)?)?;
            d.set_item("momcom", cache.momcom())?;
            d.set_item("chebmo", to_matrix(py, &rows)?)?;
        }
        Info::Fourier(run) => {
            let pad = |v: &[f64]| -> Vec<f64> {
                let mut out: Vec<f64> = vec![0.0; opts.limlst];
                out[..v.len()].copy_from_slice(v);
                out
            };
            let mut ierlst: Vec<i32> = vec![0; opts.limlst];
            ierlst[..run.ierlst.len()].copy_from_slice(&run.ierlst);
            d.set_item("lst", run.rslst.len())?;
            d.set_item("rslst", to_array(py, &pad(&run.rslst))?)?;
            d.set_item("erlst", to_array(py, &pad(&run.erlst))?)?;
            d.set_item("ierlst", int_array(py, &ierlst)?)?;
        }
    }
    Ok(d)
}

/// Run `quad` on one callback, re-raising its first exception.
fn run_one(cb: &Callback<'_>, a: f64, b: f64, opts: &QuadOpts) -> PMFResult<(Outcome, usize)> {
    let mut f = |x: f64| cb.value(x);
    let outcome: Outcome = integrate(&mut f, a, b, opts, &|| cb.failed())?;
    cb.slot().check()?;
    Ok((outcome, cb.calls()))
}

/// What follows `(y, abserr)` in a `full_output` return: the infodict, and
/// when the run did not succeed, the message (and for an infinite Fourier
/// integral, the explanation of the per-cycle codes).
fn tail<'py>(py: Python<'py>, outcome: &Outcome, opts: &QuadOpts, neval: usize) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut items: Vec<Bound<'py, PyAny>> = vec![infodict(py, outcome, opts, neval)?.into_any()];
    if outcome.ier != 0 {
        items.push(message(outcome, opts).into_pyobject(py)?.into_any());
        if matches!(outcome.info, Info::Fourier(_)) {
            items.push(explain(py)?.into_any());
        }
    }
    Ok(items)
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Adaptive Quadrature [quad]
/// Computes a definite integral of a function of one variable, to a requested
/// accuracy, by globally adaptive Gauss-Kronrod quadrature.
///
/// ## Description
/// The range is subdivided where the error is largest until the summed error
/// estimate meets `max(epsabs, epsrel * |integral|)`. Which integrator runs
/// depends on the limits and on `weight`:
///
/// * finite limits: the 21-point Gauss-Kronrod rule on each subinterval, with
///   Wynn's epsilon algorithm extrapolating the sequence of results, which
///   handles integrable end-point singularities;
/// * finite limits with `points`: the same, started from the subintervals the
///   break points delimit;
/// * an infinite limit: the range is mapped onto `(0, 1]` by
///   `x = a + (1 - t)/t` and integrated with the 15-point rule;
/// * `weight='cos'` or `'sin'`: `f(x)·cos(ωx)` or `f(x)·sin(ωx)` with
///   `ω = wvar`, by modified Clenshaw-Curtis integration with Chebyshev
///   moments; over `[a, ∞)` (or `(-∞, b]`), as a series over cycles
///   accelerated by the epsilon algorithm, to the absolute accuracy `epsabs`;
/// * `weight='alg'`, `'alg-loga'`, `'alg-logb'` or `'alg-log'`:
///   `f(x)·(x - a)^α·(b - x)^β` with `(α, β) = wvar`, times `log(x - a)`,
///   `log(b - x)` or both;
/// * `weight='cauchy'`: the Cauchy principal value of `f(x)/(x - wvar)`.
///
/// Reversed limits change the sign of the result.
///
/// ## Arguments
/// * `func` — The integrand, `func(x, *args) -> float`; with
///            `complex_func = True`, it may return a complex number.
/// * `a` — Lower limit; may be `-inf`.
/// * `b` — Upper limit; may be `inf`.
/// * `args` — Extra arguments passed to `func`. A tuple is splatted; anything
///            else is passed as one argument (default: `None`, no extra
///            arguments).
/// * `full_output` — If non-zero, also return the run's diagnostics, and a
///                   message instead of a warning when it did not succeed
///                   (default: `0`).
/// * `epsabs` — Absolute error tolerance (default: `1.49e-8`).
/// * `epsrel` — Relative error tolerance; when `epsabs <= 0` it must exceed
///              `max(50 * eps, 5e-29)` (default: `1.49e-8`).
/// * `limit` — Maximum number of subintervals; at least `1` (default: `50`).
/// * `points` — Break points inside `(a, b)` where the integrand is difficult:
///              discontinuities, kinks, singularities. Finite limits only;
///              ignored, with a warning, when `weight` is given (default:
///              `None`).
/// * `weight` — One of `'cos'`, `'sin'`, `'alg'`, `'alg-loga'`, `'alg-logb'`,
///              `'alg-log'` or `'cauchy'` (default: `None`, no weight).
/// * `wvar` — The weight's parameter: `ω` for `'cos'`/`'sin'`, the pair
///            `(α, β)`, both greater than `-1`, for the algebraic weights,
///            and the pole `c` for `'cauchy'` (default: `None`).
/// * `wopts` — `(momcom, chebmo)` from the `infodict` of an earlier run with
///             the same `'cos'`/`'sin'` weight, range and `ω`, to reuse its
///             Chebyshev moments (default: `None`).
/// * `maxp1` — Number of subdivision depths for which `'cos'`/`'sin'` keep
///             their Chebyshev moments; at least `1` (default: `50`).
/// * `limlst` — Maximum number of cycles for `'cos'`/`'sin'` over an infinite
///              range; at least `3` (default: `50`).
/// * `complex_func` — If `True`, `func` may return complex values; the real
///                    and imaginary parts are integrated separately
///                    (default: `False`).
///
/// ## Returns
/// `(y, abserr)`: the integral and an estimate of its absolute error.
/// With `full_output`, `(y, abserr, infodict)`, followed by a `message` when
/// the run did not succeed, and for a `'cos'`/`'sin'` weight over an infinite
/// range also by `explain`, a dict describing the per-cycle codes.
///
/// `infodict` holds `neval` (calls to `func`), `last` (subintervals used),
/// and arrays of length `limit` whose first `last` entries describe them:
/// `alist`/`blist` (ends; on `(0, 1]` for an infinite range), `rlist`
/// (integrals), `elist` (error estimates) and `iord` (their indices by
/// decreasing error). With `points` it adds `pts`, `level` (bisection depths)
/// and `ndin`; with `'cos'`/`'sin'` on a finite range, `nnlog`, `momcom` and
/// `chebmo`; over an infinite range those are replaced by `lst`, `rslst`,
/// `erlst` and `ierlst`, the cycles' count, results, errors and statuses.
///
/// With `complex_func = True`, `y` and `abserr` are complex, and the third
/// element is `{'real': ..., 'imag': ...}`, holding the diagnostics of each
/// part as a tuple.
///
/// Raises `IntegrationWarning` when the run did not succeed and `full_output`
/// is off, and `ValueError` for invalid input.
///
/// ## Notes
/// The status codes behind the warning: `1`, `limit` subintervals were used;
/// `2`, roundoff prevents the requested accuracy; `3`, the integrand behaves
/// extremely badly somewhere; `4`, the extrapolation did not converge; `5`,
/// the integral is probably divergent. For an infinite Fourier integral, `1`
/// means `limlst` cycles were used and `7` that some cycle failed.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.integrate import quad
///
/// >>> y, err = quad(lambda x: x**2, 0, 4)
/// >>> round(y, 12)
/// 21.333333333333
///
/// >>> y, err = quad(lambda x: math.exp(-x), 0, math.inf)
/// >>> round(y, 12)
/// 1.0
///
/// >>> y, err = quad(lambda x: 1 / math.sqrt(x), 0, 1)
/// >>> round(y, 12)
/// 2.0
///
/// >>> y, err = quad(lambda x, a: a * x, 0, 1, args=(3,))
/// >>> round(y, 12)
/// 1.5
///
/// >>> y, err = quad(lambda x: math.exp(-x), 0, math.inf, weight='cos', wvar=1)
/// >>> round(y, 10)
/// 0.5
///
/// >>> y, err = quad(lambda x: 1.0, -1, 2, weight='cauchy', wvar=0.0)
/// >>> round(y, 12) == round(math.log(2), 12)
/// True
///
/// >>> y, err, info = quad(lambda x: abs(x - 0.3), 0, 1, points=[0.3], full_output=1)
/// >>> round(y, 12), info['last']
/// (0.29, 2)
/// ```
///
/// ## References
/// * [QUADPACK: A Subroutine Package for Automatic Integration](https://doi.org/10.1007/978-3-642-61786-7)
/// * [Gauss–Kronrod quadrature formula](https://en.wikipedia.org/wiki/Gauss%E2%80%93Kronrod_quadrature_formula)
/// * [Shanks transformation and Wynn's epsilon algorithm](https://en.wikipedia.org/wiki/Shanks_transformation)
#[pyfunction(name = "quad")]
#[pyo3(signature = (
    func,
    a,
    b,
    args = None,
    full_output = 0,
    epsabs = 1.49e-8,
    epsrel = 1.49e-8,
    limit = 50,
    points = None,
    weight = None,
    wvar = None,
    wopts = None,
    maxp1 = 50,
    limlst = 50,
    complex_func = false
))]
#[allow(clippy::too_many_arguments)]
pub fn quad_py<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    args: Option<Bound<'py, PyAny>>,
    full_output: i64,
    epsabs: f64,
    epsrel: f64,
    limit: i64,
    points: Option<Bound<'py, PyAny>>,
    weight: Option<String>,
    wvar: Option<Bound<'py, PyAny>>,
    wopts: Option<Bound<'py, PyAny>>,
    maxp1: i64,
    limlst: i64,
    complex_func: bool,
) -> PMFResult<Py<PyAny>> {
    let opts: QuadOpts = parse_opts(
        py, epsabs, epsrel, limit, points.as_ref(), weight.as_deref(), wvar.as_ref(), wopts.as_ref(), maxp1, limlst,
    )?;
    let extra: Vec<Bound<'py, PyAny>> = extra_args(args.as_ref());
    let full: bool = full_output != 0;

    if !complex_func {
        let cb: Callback<'py> = Callback::new(py, func, extra, ErrSlot::new());
        let (outcome, neval): (Outcome, usize) = run_one(&cb, a, b, &opts)?;
        if !full {
            if outcome.ier != 0 {
                PMFWarning::integration(message(&outcome, &opts)).emit(py)?;
            }
            return Ok((outcome.result, outcome.abserr).into_pyobject(py)?.into_any().unbind());
        }
        let mut items: Vec<Bound<'py, PyAny>> = vec![
            outcome.result.into_pyobject(py)?.into_any(),
            outcome.abserr.into_pyobject(py)?.into_any(),
        ];
        items.extend(tail(py, &outcome, &opts, neval)?);
        return Ok(PyTuple::new(py, items)?.into_any().unbind());
    }

    let slot = ErrSlot::new();
    let mut runs: Vec<(Outcome, usize)> = Vec::with_capacity(2);
    for part in [Part::Real, Part::Imag] {
        let cb: Callback<'py> = Callback::new(py, func.clone(), extra.clone(), slot.clone()).with_part(part);
        runs.push(run_one(&cb, a, b, &opts)?);
    }
    let (re, im): (&Outcome, &Outcome) = (&runs[0].0, &runs[1].0);
    let value: Bound<'py, PyComplex> = PyComplex::from_doubles(py, re.result, im.result);
    let err: Bound<'py, PyComplex> = PyComplex::from_doubles(py, re.abserr, im.abserr);
    if !full {
        for (outcome, _) in &runs {
            if outcome.ier != 0 {
                PMFWarning::integration(message(outcome, &opts)).emit(py)?;
            }
        }
        return Ok((value, err).into_pyobject(py)?.into_any().unbind());
    }
    let parts: Bound<'py, PyDict> = PyDict::new(py);
    for (key, (outcome, neval)) in ["real", "imag"].into_iter().zip(&runs) {
        parts.set_item(key, PyTuple::new(py, tail(py, outcome, &opts, *neval)?)?)?;
    }
    Ok((value, err, parts).into_pyobject(py)?.into_any().unbind())
}
