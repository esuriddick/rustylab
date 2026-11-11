//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PySequence, PyString};
use crate::pyerr::{PMFError, PMFResult, PMFWarning};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::rc::Rc;
use crate::integrate::callback::{extra_args, Callback, ErrSlot};
use crate::integrate::quad::{check_eps, integrate, message, parse_opts, Outcome, QuadOpts};

//-----------------------------------------------------------------------------#
// ---- ITERATED INTEGRATION
//-----------------------------------------------------------------------------#
// A multiple integral as nested one-dimensional ones: the integrand of level
// `i` is the integral over level `i - 1` with the outer variables fixed, down
// to level 0, where the user's function is called. `x_0` is the innermost
// variable, and every range and options callable of level `i` receives the
// outer variables `x_{i+1}, ..., x_{n-1}` in that order. All callbacks share
// one error slot, so the first exception anywhere stops every level and is
// re-raised unchanged.

// RUST
//-----------------------------------------------------------------------------#
/// One end of a range in `dblquad`/`tplquad`: a constant, or a callable of
/// the outer variables (without `args`).
enum End<'py> {
    Const(f64),
    Func(Callback<'py>),
}

impl<'py> End<'py> {
    fn read(py: Python<'py>, obj: &Bound<'py, PyAny>, slot: &Rc<ErrSlot>, name: &str) -> PMFResult<Self> {
        if obj.is_callable() {
            return Ok(End::Func(Callback::new(py, obj.clone(), vec![], slot.clone())));
        }
        obj.extract::<f64>().map(End::Const).map_err(|_| PMFError::type_error(format!(
            "{name} must be a number or a callable."
        )))
    }

    fn at(&self, outer: &[f64]) -> f64 {
        match self {
            End::Const(v) => *v,
            End::Func(cb) => cb.value_at(outer),
        }
    }
}

/// A level's range.
enum Range<'py> {
    Fixed(f64, f64),
    /// `nquad`: `range(*outer, *args) -> (lo, hi)`.
    Func(Callback<'py>),
    /// `dblquad`/`tplquad`: separate ends; `reverse` passes the outer
    /// variables outermost first, as `tplquad`'s `qfun(x, y)` takes them.
    Ends(End<'py>, End<'py>, bool),
}

/// A level's options.
enum Opts<'py> {
    Fixed(QuadOpts),
    /// `opts(*outer, *args) -> dict`.
    Func(Callback<'py>),
}

/// Everything one nested integration needs.
struct Nest<'py> {
    py: Python<'py>,
    func: Callback<'py>,
    ranges: Vec<Range<'py>>,
    opts: Vec<Opts<'py>>,
    slot: Rc<ErrSlot>,
}

fn pair(obj: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let v: Vec<f64> = obj.extract()?;
    if v.len() != 2 {
        return Err(PMFError::value("A range must hold exactly two numbers: (lower, upper).").into());
    }
    Ok((v[0], v[1]))
}

/// Options from a dict of `quad` keyword arguments.
fn opts_from_dict(py: Python<'_>, d: &Bound<'_, PyAny>) -> PMFResult<QuadOpts> {
    let d: &Bound<'_, PyDict> = d.cast::<PyDict>()
        .map_err(|_| PMFError::type_error("opts must hold dicts of quad options, or callables returning them."))?;
    const KEYS: [&str; 9] = ["epsabs", "epsrel", "limit", "points", "weight", "wvar", "wopts", "maxp1", "limlst"];
    for key in d.keys() {
        let key: String = key.extract()?;
        if !KEYS.contains(&key.as_str()) {
            return Err(PMFError::type_error(format!("Unknown quad option '{key}'.")));
        }
    }
    let base: QuadOpts = QuadOpts::default();
    let get = |k: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(d.get_item(k)?.filter(|v: &Bound<'_, PyAny>| !v.is_none()))
    };
    let num = |k: &str, default: f64| -> PMFResult<f64> {
        Ok(match get(k)? { Some(v) => v.extract()?, None => default })
    };
    let int = |k: &str, default: usize| -> PMFResult<i64> {
        Ok(match get(k)? { Some(v) => v.extract()?, None => default as i64 })
    };
    let weight: Option<String> = match get("weight")? { Some(v) => Some(v.extract()?), None => None };
    parse_opts(
        py, num("epsabs", base.epsabs)?, num("epsrel", base.epsrel)?, int("limit", base.limit)?,
        get("points")?.as_ref(), weight.as_deref(), get("wvar")?.as_ref(), get("wopts")?.as_ref(),
        int("maxp1", base.maxp1)?, int("limlst", base.limlst)?,
    )
}

impl<'py> Nest<'py> {
    /// Record an error raised outside a callback, and give up on this value.
    fn fail(&self, e: PMFError) -> f64 {
        self.slot.record(PyErr::from(e));
        f64::NAN
    }

    /// The integral over level `level`, the outer variables fixed at `outer`
    /// (innermost first): its value and error estimate.
    fn level(&self, level: usize, outer: &[f64]) -> (f64, f64) {
        if self.slot.failed() {
            return (f64::NAN, f64::NAN);
        }
        let (lo, hi): (f64, f64) = match &self.ranges[level] {
            Range::Fixed(lo, hi) => (*lo, *hi),
            Range::Func(cb) => {
                let leading: Vec<Bound<'py, PyAny>> = outer.iter().map(|&x: &f64| PyFloat::new(self.py, x).into_any()).collect();
                let Some(r) = cb.call(leading) else {
                    return (f64::NAN, f64::NAN);
                };
                match pair(&r) {
                    Ok(p) => p,
                    Err(e) => {
                        self.slot.record(e);
                        return (f64::NAN, f64::NAN);
                    }
                }
            }
            Range::Ends(lo, hi, reverse) => {
                let order: Vec<f64> = if *reverse { outer.iter().rev().copied().collect() } else { outer.to_vec() };
                (lo.at(&order), hi.at(&order))
            }
        };
        let owned: QuadOpts;
        let opts: &QuadOpts = match &self.opts[level] {
            Opts::Fixed(o) => o,
            Opts::Func(cb) => {
                let leading: Vec<Bound<'py, PyAny>> = outer.iter().map(|&x: &f64| PyFloat::new(self.py, x).into_any()).collect();
                let Some(d) = cb.call(leading) else {
                    return (f64::NAN, f64::NAN);
                };
                match opts_from_dict(self.py, &d) {
                    Ok(o) => {
                        owned = o;
                        &owned
                    }
                    Err(e) => return (self.fail(e), f64::NAN),
                }
            }
        };
        if self.slot.failed() {
            return (f64::NAN, f64::NAN);
        }
        let mut f = |x: f64| -> f64 {
            let mut xs: Vec<f64> = Vec::with_capacity(outer.len() + 1);
            xs.push(x);
            xs.extend_from_slice(outer);
            if level == 0 { self.func.value_at(&xs) } else { self.level(level - 1, &xs).0 }
        };
        let outcome: Outcome = match integrate(&mut f, lo, hi, opts, &|| self.slot.failed()) {
            Ok(o) => o,
            Err(e) => return (self.fail(e), f64::NAN),
        };
        if outcome.ier != 0
            && !self.slot.failed()
            && let Err(e) = PMFWarning::integration(message(&outcome, opts)).emit(self.py)
        {
            return (self.fail(e), f64::NAN);
        }
        (outcome.result, outcome.abserr)
    }

    /// The whole integral, re-raising the first exception of any callback.
    fn run(&self) -> PMFResult<(f64, f64)> {
        let top: usize = self.ranges.len() - 1;
        let result: (f64, f64) = self.level(top, &[]);
        self.slot.check()?;
        Ok(result)
    }
}

/// `dblquad`/`tplquad`'s options at every level.
fn simple_opts(epsabs: f64, epsrel: f64) -> PMFResult<QuadOpts> {
    check_eps(epsabs, epsrel)?;
    Ok(QuadOpts { epsabs, epsrel, ..QuadOpts::default() })
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Double Integral [dblquad]
/// Computes a double integral over a region bounded by two curves.
///
/// ## Description
/// Computes `∫_a^b ∫_{gfun(x)}^{hfun(x)} func(y, x) dy dx` as nested calls of
/// `quad`: the inner integral over `y` is evaluated, to the same tolerances,
/// at every point the outer integration over `x` needs. Either limit of the
/// inner integral may be a constant instead of a curve, and any limit may be
/// infinite. Note the argument order: `func` takes `y` first.
///
/// ## Arguments
/// * `func` — The integrand, `func(y, x, *args) -> float`.
/// * `a` — Lower limit of `x`.
/// * `b` — Upper limit of `x`.
/// * `gfun` — Lower limit of `y`: `gfun(x) -> float`, or a number.
/// * `hfun` — Upper limit of `y`: `hfun(x) -> float`, or a number.
/// * `args` — Extra arguments passed to `func` (default: `None`).
/// * `epsabs` — Absolute tolerance of each one-dimensional integral
///              (default: `1.49e-8`).
/// * `epsrel` — Relative tolerance of each one-dimensional integral
///              (default: `1.49e-8`).
///
/// ## Returns
/// `(y, abserr)`: the integral and the error estimate of the outer
/// integration. Raises `IntegrationWarning` when an inner or outer
/// integration does not succeed.
///
/// ## Examples
/// ```
/// >>> import math
/// >>> from rustylab.integrate import dblquad
///
/// >>> y, err = dblquad(lambda y, x: x * y, 0, 1, 0, lambda x: x)
/// >>> round(y, 12)
/// 0.125
///
/// >>> y, err = dblquad(lambda y, x: math.exp(-x*x - y*y), -math.inf, math.inf, -math.inf, math.inf)
/// >>> round(y, 8) == round(math.pi, 8)
/// True
/// ```
///
/// ## References
/// * [Multiple integral](https://en.wikipedia.org/wiki/Multiple_integral)
/// * [Fubini's theorem](https://en.wikipedia.org/wiki/Fubini%27s_theorem)
#[pyfunction(name = "dblquad")]
#[pyo3(signature = (func, a, b, gfun, hfun, args = None, epsabs = 1.49e-8, epsrel = 1.49e-8))]
#[allow(clippy::too_many_arguments)]
pub fn dblquad_py<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    gfun: Bound<'py, PyAny>,
    hfun: Bound<'py, PyAny>,
    args: Option<Bound<'py, PyAny>>,
    epsabs: f64,
    epsrel: f64,
) -> PMFResult<(f64, f64)> {
    let opts: QuadOpts = simple_opts(epsabs, epsrel)?;
    let slot: Rc<ErrSlot> = ErrSlot::new();
    let nest: Nest<'py> = Nest {
        py,
        func: Callback::new(py, func, extra_args(args.as_ref()), slot.clone()),
        ranges: vec![
            Range::Ends(End::read(py, &gfun, &slot, "gfun")?, End::read(py, &hfun, &slot, "hfun")?, false),
            Range::Fixed(a, b),
        ],
        opts: vec![Opts::Fixed(opts.clone()), Opts::Fixed(opts)],
        slot,
    };
    nest.run()
}

/// # Triple Integral [tplquad]
/// Computes a triple integral over a region bounded by curves and surfaces.
///
/// ## Description
/// Computes `∫_a^b ∫_{gfun(x)}^{hfun(x)} ∫_{qfun(x, y)}^{rfun(x, y)}
/// func(z, y, x) dz dy dx` as nested calls of `quad`. Any limit of the inner
/// integrals may be a constant instead of a function. Note the argument
/// orders: `func` takes `z` first, while `qfun` and `rfun` take `(x, y)`.
///
/// ## Arguments
/// * `func` — The integrand, `func(z, y, x, *args) -> float`.
/// * `a` — Lower limit of `x`.
/// * `b` — Upper limit of `x`.
/// * `gfun` — Lower limit of `y`: `gfun(x) -> float`, or a number.
/// * `hfun` — Upper limit of `y`: `hfun(x) -> float`, or a number.
/// * `qfun` — Lower limit of `z`: `qfun(x, y) -> float`, or a number.
/// * `rfun` — Upper limit of `z`: `rfun(x, y) -> float`, or a number.
/// * `args` — Extra arguments passed to `func` (default: `None`).
/// * `epsabs` — Absolute tolerance of each one-dimensional integral
///              (default: `1.49e-8`).
/// * `epsrel` — Relative tolerance of each one-dimensional integral
///              (default: `1.49e-8`).
///
/// ## Returns
/// `(y, abserr)`: the integral and the error estimate of the outermost
/// integration. Raises `IntegrationWarning` when any integration does not
/// succeed.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import tplquad
///
/// >>> y, err = tplquad(lambda z, y, x: x * y * z, 0, 1, 0, 1, 0, lambda x, y: x + y)
/// >>> round(y, 12)
/// 0.236111111111
/// ```
///
/// ## References
/// * [Multiple integral](https://en.wikipedia.org/wiki/Multiple_integral)
/// * [Fubini's theorem](https://en.wikipedia.org/wiki/Fubini%27s_theorem)
#[pyfunction(name = "tplquad")]
#[pyo3(signature = (func, a, b, gfun, hfun, qfun, rfun, args = None, epsabs = 1.49e-8, epsrel = 1.49e-8))]
#[allow(clippy::too_many_arguments)]
pub fn tplquad_py<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    a: f64,
    b: f64,
    gfun: Bound<'py, PyAny>,
    hfun: Bound<'py, PyAny>,
    qfun: Bound<'py, PyAny>,
    rfun: Bound<'py, PyAny>,
    args: Option<Bound<'py, PyAny>>,
    epsabs: f64,
    epsrel: f64,
) -> PMFResult<(f64, f64)> {
    let opts: QuadOpts = simple_opts(epsabs, epsrel)?;
    let slot: Rc<ErrSlot> = ErrSlot::new();
    let nest: Nest<'py> = Nest {
        py,
        func: Callback::new(py, func, extra_args(args.as_ref()), slot.clone()),
        ranges: vec![
            Range::Ends(End::read(py, &qfun, &slot, "qfun")?, End::read(py, &rfun, &slot, "rfun")?, true),
            Range::Ends(End::read(py, &gfun, &slot, "gfun")?, End::read(py, &hfun, &slot, "hfun")?, false),
            Range::Fixed(a, b),
        ],
        opts: vec![Opts::Fixed(opts.clone()), Opts::Fixed(opts.clone()), Opts::Fixed(opts)],
        slot,
    };
    nest.run()
}

/// # N-Dimensional Integral [nquad]
/// Computes an integral over any number of variables, with ranges and
/// options that may depend on the outer variables.
///
/// ## Description
/// Computes `∫...∫ func(x_0, x_1, ..., x_{n-1}) dx_0 ... dx_{n-1}` as nested
/// calls of `quad`, `x_0` innermost. Each range is a pair `(lo, hi)` or a
/// callable `ranges[i](x_{i+1}, ..., x_{n-1}, *args)` returning one, so a
/// variable's limits may depend on the variables outside it. Each level's
/// `quad` options are given the same way, as a dict or a callable returning
/// one.
///
/// ## Arguments
/// * `func` — The integrand, `func(x_0, ..., x_{n-1}, *args) -> float`.
/// * `ranges` — One range per variable, innermost first: a pair `(lo, hi)`
///              or a callable returning one.
/// * `args` — Extra arguments passed to `func` and to callable ranges and
///            options (default: `None`).
/// * `opts` — `quad` options (`epsabs`, `epsrel`, `limit`, `points`, `weight`,
///            `wvar`, `wopts`, `maxp1`, `limlst`): one dict for every level,
///            or a sequence with one dict or callable per level (default:
///            `None`, `quad`'s defaults).
/// * `full_output` — If `True`, also return `{'neval': n}`, the number of
///                   calls to `func` (default: `False`).
///
/// ## Returns
/// `(result, abserr)`, the integral and the error estimate of the outermost
/// integration, or `(result, abserr, {'neval': n})` with `full_output`.
/// Raises `IntegrationWarning` when any integration does not succeed.
///
/// ## Examples
/// ```
/// >>> from rustylab.integrate import nquad
///
/// >>> y, err = nquad(lambda x, y: x * y, [[0, 1], [0, 2]])
/// >>> round(y, 12)
/// 1.0
///
/// >>> y, err = nquad(lambda x, y, a: a * x * y, [lambda y, a: (0, y), [0, 1]], args=(2,))
/// >>> round(y, 12)
/// 0.25
///
/// >>> y, err, info = nquad(lambda x, y: x * y, [[0, 1], [0, 1]], full_output=True)
/// >>> info
/// {'neval': 441}
/// ```
///
/// ## References
/// * [Multiple integral](https://en.wikipedia.org/wiki/Multiple_integral)
/// * [Fubini's theorem](https://en.wikipedia.org/wiki/Fubini%27s_theorem)
#[pyfunction(name = "nquad")]
#[pyo3(signature = (func, ranges, args = None, opts = None, full_output = false))]
pub fn nquad_py<'py>(
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    ranges: Bound<'py, PyAny>,
    args: Option<Bound<'py, PyAny>>,
    opts: Option<Bound<'py, PyAny>>,
    full_output: bool,
) -> PMFResult<Py<PyAny>> {
    let extra: Vec<Bound<'py, PyAny>> = extra_args(args.as_ref());
    let slot: Rc<ErrSlot> = ErrSlot::new();
    let items: Vec<Bound<'py, PyAny>> = ranges.try_iter()
        .map_err(|_| PMFError::type_error("ranges must be a sequence of ranges."))?
        .collect::<PyResult<_>>()?;
    if items.is_empty() {
        return Err(PMFError::value("ranges must hold at least one range."));
    }
    let n: usize = items.len();
    let ranges: Vec<Range<'py>> = items.iter().map(|r: &Bound<'py, PyAny>| -> PMFResult<Range<'py>> {
        if r.is_callable() {
            return Ok(Range::Func(Callback::new(py, r.clone(), extra.clone(), slot.clone())));
        }
        let (lo, hi): (f64, f64) = pair(r)
            .map_err(|_| PMFError::type_error("Each range must be a pair (lo, hi) or a callable returning one."))?;
        Ok(Range::Fixed(lo, hi))
    }).collect::<PMFResult<_>>()?;

    let level_opts = |o: &Bound<'py, PyAny>| -> PMFResult<Opts<'py>> {
        if o.is_callable() {
            return Ok(Opts::Func(Callback::new(py, o.clone(), extra.clone(), slot.clone())));
        }
        Ok(Opts::Fixed(opts_from_dict(py, o)?))
    };
    let opts: Vec<Opts<'py>> = match opts {
        None => (0..n).map(|_| Opts::Fixed(QuadOpts::default())).collect(),
        Some(o) if o.is_none() => (0..n).map(|_| Opts::Fixed(QuadOpts::default())).collect(),
        Some(o) if o.is_instance_of::<PyDict>() || o.is_callable() => {
            (0..n).map(|_| level_opts(&o)).collect::<PMFResult<_>>()?
        }
        Some(o) => {
            if !o.is_instance_of::<PySequence>() || o.is_instance_of::<PyString>() {
                return Err(PMFError::type_error("opts must be a dict, a callable, or a sequence of them."));
            }
            let list: Vec<Bound<'py, PyAny>> = o.try_iter()?.collect::<PyResult<_>>()?;
            if list.len() != n {
                return Err(PMFError::value(format!(
                    "opts must hold one entry per range: got {} for {n} ranges.", list.len()
                )));
            }
            list.iter().map(level_opts).collect::<PMFResult<_>>()?
        }
    };

    let nest: Nest<'py> = Nest { py, func: Callback::new(py, func, extra, slot.clone()), ranges, opts, slot };
    let (result, abserr): (f64, f64) = nest.run()?;
    if full_output {
        let info: Bound<'py, PyDict> = PyDict::new(py);
        info.set_item("neval", nest.func.calls())?;
        return Ok((result, abserr, info).into_pyobject(py)?.into_any().unbind());
    }
    Ok((result, abserr).into_pyobject(py)?.into_any().unbind())
}
