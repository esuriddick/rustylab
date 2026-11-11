//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyTuple};
use crate::pyerr::PMFError;

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use crate::optimize::pycall::PyNumber;
use crate::utils::Complex64;

//-----------------------------------------------------------------------------#
// ---- PYTHON ↔ RUST BRIDGE FOR THE INTEGRATORS
//-----------------------------------------------------------------------------#
// The integrators only see `FnMut(f64) -> f64` closures. This file builds them
// from Python callables with the error discipline `optimize` uses: the first
// exception any callback raises is stored, every later call returns NaN
// without entering Python, the integrator is told to stop, and the caller
// re-raises the stored exception unchanged. Several callbacks of one call
// (the integrand and the range functions of `nquad`, say) share one slot.

// RUST
//-----------------------------------------------------------------------------#
/// Where the first exception raised by any callback of one call is kept.
#[derive(Default)]
pub struct ErrSlot {
    err: RefCell<Option<PyErr>>,
}

impl ErrSlot {
    pub fn new() -> Rc<Self> {
        Rc::new(Self::default())
    }

    pub fn failed(&self) -> bool {
        self.err.borrow().is_some()
    }

    pub fn record(&self, e: PyErr) {
        let mut slot: std::cell::RefMut<'_, Option<PyErr>> = self.err.borrow_mut();
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    /// The stored exception, as an error to return, if there is one.
    pub fn check(&self) -> Result<(), PMFError> {
        match self.err.borrow_mut().take() {
            Some(e) => Err(PMFError::from(e)),
            None => Ok(()),
        }
    }
}

/// `args` as the extra positional arguments: a tuple is splatted, `None` is
/// none, and anything else is a single argument (`args=3` ≡ `args=(3,)`, and a
/// list is passed whole).
pub fn extra_args<'py>(args: Option<&Bound<'py, PyAny>>) -> Vec<Bound<'py, PyAny>> {
    match args {
        None => vec![],
        Some(a) if a.is_none() => vec![],
        Some(a) => match a.cast::<PyTuple>() {
            Ok(t) => t.iter().collect(),
            Err(_) => vec![a.clone()],
        },
    }
}

/// Which part of a complex return value an integrand stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Real,
    Imag,
}

/// A Python callable with its extra arguments, its share of an error slot,
/// and a count of the calls made.
pub struct Callback<'py> {
    py: Python<'py>,
    func: Bound<'py, PyAny>,
    args: Vec<Bound<'py, PyAny>>,
    slot: Rc<ErrSlot>,
    calls: Cell<usize>,
    part: Option<Part>,
}

impl<'py> Callback<'py> {
    pub fn new(py: Python<'py>, func: Bound<'py, PyAny>, args: Vec<Bound<'py, PyAny>>, slot: Rc<ErrSlot>) -> Self {
        Self { py, func, args, slot, calls: Cell::new(0), part: None }
    }

    /// The same callable, read as a complex function of which only `part` is
    /// integrated.
    pub fn with_part(mut self, part: Part) -> Self {
        self.part = Some(part);
        self
    }

    pub fn failed(&self) -> bool {
        self.slot.failed()
    }

    pub fn slot(&self) -> &Rc<ErrSlot> {
        &self.slot
    }

    /// Calls made so far.
    pub fn calls(&self) -> usize {
        self.calls.get()
    }

    /// `func(*leading, *args)`, or `None` once any callback of this call has
    /// failed or this one raises.
    pub fn call(&self, leading: Vec<Bound<'py, PyAny>>) -> Option<Bound<'py, PyAny>> {
        if self.failed() {
            return None;
        }
        self.calls.set(self.calls.get() + 1);
        let result: PyResult<Bound<'py, PyAny>> = if self.args.is_empty() && leading.len() == 1 {
            self.func.call1((leading.into_iter().next().expect("one argument"),))
        } else {
            let mut items: Vec<Bound<'py, PyAny>> = leading;
            items.extend(self.args.iter().cloned());
            PyTuple::new(self.py, items).and_then(|t: Bound<'py, PyTuple>| self.func.call1(t))
        };
        match result {
            Ok(v) => Some(v),
            Err(e) => {
                self.slot.record(e);
                None
            }
        }
    }

    /// `func(*xs, *args)` as a float (or as the chosen part of a complex);
    /// NaN on failure.
    pub fn value_at(&self, xs: &[f64]) -> f64 {
        let leading: Vec<Bound<'py, PyAny>> = xs.iter().map(|&x: &f64| PyFloat::new(self.py, x).into_any()).collect();
        let Some(r) = self.call(leading) else {
            return f64::NAN;
        };
        let value: PyResult<f64> = match self.part {
            None => r.extract::<f64>(),
            Some(part) => Complex64::from_py(&r).map(|z: Complex64| match part {
                Part::Real => z.re,
                Part::Imag => z.im,
            }),
        };
        value.unwrap_or_else(|e: PyErr| {
            self.slot.record(e);
            f64::NAN
        })
    }

    /// `func(x, *args)` as a float; NaN on failure.
    pub fn value(&self, x: f64) -> f64 {
        self.value_at(&[x])
    }
}
