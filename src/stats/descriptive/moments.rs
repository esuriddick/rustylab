//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyIterator, PyList};
use pyo3_polars::{PyDataFrame, PySeries};
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{INFINITY, NAN, NEG_INFINITY};
use polars::prelude::*;
use rayon::prelude::*;
use crate::constants::{FSUM_BATCH_VALUES, FSUM_BATCH_MIN_ROWS, FSUM_BUCKET_MIN_ROWS};
use crate::misc::fsum::{fsum_grain, fsum_int_into, ExpBuckets, FsumState, IntHalves};
use crate::utils::{
    polars_value_err, BroadcastIn, in_pool, two_sum, two_prod, dd_add, dd_div, dd_mul, dd_sub, dd_sqrt,
};

//-----------------------------------------------------------------------------#
// ---- EXACT SHIFTED MOMENTS
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// Parameter 'nan_policy' -> What to do with a missing observation.
///
/// `Propagate` refuses to guess and returns a NaN result; `Omit` drops the missing
/// values and works with whatever is left; `Raise` treats them as a caller error and fails.
///
/// Polars has two spellings of "missing": a `null` and a float `NaN`. Both are treated
/// identically here, and both are governed by this policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanPolicy {
    Propagate,
    Omit,
    Raise,
}

impl NanPolicy {
    /// Turns the Python string into the enum, and rejects anything else with a message
    /// naming the three spellings that are accepted.
    ///
    /// Named 'from_name' rather than 'from_str' so that it cannot be confused with, or
    /// shadowed by, 'std::str::FromStr::from_str'.
    pub fn from_name(s: &str) -> PMFResult<Self> {
        match s {
            "propagate" => Ok(NanPolicy::Propagate)
            ,"omit" => Ok(NanPolicy::Omit)
            ,"raise" => Ok(NanPolicy::Raise)
            ,other => Err(PMFError::value(format!(
                "Parameter 'nan_policy' must be one of 'propagate', 'omit' or 'raise', got '{other}'."
            ))),
        }
    }
}

/// How far up the power sums a fold goes. Each step costs more per row, so a caller asks
/// for no more than it reads back: `len` needs only the counts, `sum` and `mean` the first
/// power, `var`, `std` and `ttest_1samp` the second.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Order {
    /// Counts only: `s1` and `s2` stay zero, and no min/max is taken, so `uniform` is `None`.
    Count,
    /// Adds Σ(x − shift); `s2` stays zero.
    First,
    /// Adds Σ(x − shift) and Σ(x − shift)².
    Second,
}

/// Everything one column contributes to a reduction or a test: exact shifted power sums,
/// how many observations were missing, and whether every kept observation was the same value.
///
/// These few numbers are all a mean, a variance or a t-test needs, which is why the
/// counting pass and the arithmetic pass can be separated: this is the boundary between them.
///
/// The sums are taken about `shift` and accumulated exactly: a long slice through
/// `ExpBuckets`, whose totals are then handed to `FsumState`, and a short one straight into
/// `FsumState`. The value is the correctly-rounded exact total whatever order the input
/// arrived in. That is what makes the result reproducible: it cannot depend on how many
/// threads ran, how Polars split the scan, or which morsel landed first.
#[derive(Debug, Clone, Copy)]
pub struct Moments {
    /// The power sums this fold went up to.
    pub order: Order,

    /// Kept observations: neither null nor NaN.
    pub n: u64,

    /// Σ(x − shift), the exact total as a (hi, lo) pair. Zero below `Order::First`.
    pub s1: (f64, f64),

    /// Σ(x − shift)², the exact total as a (hi, lo) pair. Zero below `Order::Second`.
    pub s2: (f64, f64),

    /// n·M2 = n·Σd² − (Σd)², formed exactly from the two sums' partials and rounded once to a
    /// (hi, lo) pair. `None` below `Order::Second`, and whenever a sum is not finite or a
    /// product leaves the range of `f64`; `m2` and `var` then fall back to `s1` and `s2`.
    pub nm2: Option<(f64, f64)>,

    /// Nulls and NaNs: counted, never folded.
    pub missing: u64,

    /// `Some(v)` when every kept observation was the same finite value `v`, so the sample
    /// variance is exactly zero. Decided from the min and max, never from the cancelled sums.
    pub uniform: Option<f64>,

    /// The value subtracted from every observation before it was folded.
    pub shift: f64,
}

impl Moments {
    /// Σx. With a zero shift this is exactly `misc::fsum`'s value, infinities and NaN
    /// included; otherwise n·shift is added back in double-double before the one final
    /// rounding.
    pub fn sum(&self) -> f64 {
        debug_assert!(self.order >= Order::First);
        if self.shift == 0.0 {
            return self.s1.0;
        }
        let back: (f64, f64) = two_prod(self.n as f64, self.shift);
        if !(back.0.is_finite() && self.s1.0.is_finite()) {
            return back.0 + self.s1.0;
        }
        let t: (f64, f64) = dd_add(back, self.s1);
        t.0 + t.1
    }

    /// x̄: the exact Σ(x − shift) divided by n in double-double and shifted back, so the
    /// only rounding that matters is the last one. NaN with no observation.
    pub fn mean(&self) -> f64 {
        debug_assert!(self.order >= Order::First);
        if self.n == 0 {
            return NAN;
        }
        // A constant sample's mean is that value exactly. Zero is left to the sums, whose
        // sign does not depend on which of 0.0 and -0.0 the min and max happened to keep.
        if let Some(v) = self.uniform.filter(|&v: &f64| v != 0.0) {
            return v;
        }
        let n: f64 = self.n as f64;
        if !self.s1.0.is_finite() {
            return self.shift + self.s1.0 / n;
        }
        let m: (f64, f64) = dd_add((self.shift, 0.0), dd_div(self.s1, (n, 0.0)));
        m.0 + m.1
    }

    /// Whether every kept observation was the same finite value, so the spread is exactly
    /// zero. Trusted only while the shift itself stayed finite: if v − shift overflowed, the
    /// sums are poisoned and the spread has to follow them.
    fn is_constant(&self) -> bool {
        self.uniform.is_some() && self.s1.0.is_finite()
    }

    /// M2 = Σ(x − x̄)², the sum of squared deviations. NaN with no observation.
    ///
    /// Read off `nm2` whenever it exists: n·M2 is exact up to its single rounding, so M2 is
    /// within an ulp of the true value however far the mean sits from the shift. Without
    /// it - a non-finite sum, or squares beyond the range of `f64` - `m2_from_pairs` answers.
    pub fn m2(&self) -> f64 {
        debug_assert!(self.order == Order::Second);
        if self.is_constant() {
            return 0.0;
        }
        match self.nm2 {
            Some(nm2) => {
                let m: (f64, f64) = dd_div(nm2, (self.n as f64, 0.0));
                m.0 + m.1
            }
            None => self.m2_from_pairs(),
        }
    }

    /// The fallback: M2 = Σd² − (Σd)²/n from the two rounded pairs.
    ///
    /// Both totals are exact pairs of error-free-transformed inputs, so taking the difference
    /// in double-double resolves the cancellation to ~eps·(1 + eps·t²/df), with
    /// t = (x̄ − shift)/(s/√n): full precision until |t| nears 1e8 (in f64 the error was
    /// eps·(1 + t²/df)). The quotient is taken before the product so the correction only
    /// overflows where the true value does. Non-finite totals keep the plain f64 spelling and
    /// its NaN/inf semantics. `raw < 0.0` is false for NaN, so clamping does not turn an
    /// infinity-poisoned sum into a spurious zero variance.
    fn m2_from_pairs(&self) -> f64 {
        let n: f64 = self.n as f64;
        let raw: f64 = if self.s1.0.is_finite() && self.s2.0.is_finite() {
            let corr: (f64, f64) = dd_mul(dd_div(self.s1, (n, 0.0)), self.s1);
            if corr.0.is_finite() {
                let r: (f64, f64) = dd_sub(self.s2, corr);
                r.0 + r.1
            } else {
                self.s2.0 - corr.0
            }
        } else {
            self.s2.0 - self.s1.0 * self.s1.0 / n
        };
        if raw < 0.0 { 0.0 } else { raw }
    }

    /// M2 / (n − ddof) as an unevaluated (hi, lo) pair, so `std` can take its root before
    /// the one rounding. NaN when n − ddof is not positive, the empty sample included.
    ///
    /// With `nm2` this is n·M2 / (n·(n − ddof)), the denominator held exactly as a pair.
    fn var_pair(&self, ddof: u64) -> (f64, f64) {
        if self.n <= ddof {
            return (NAN, 0.0);
        }
        let dof: f64 = (self.n - ddof) as f64;
        match self.nm2 {
            Some(nm2) if !self.is_constant() => dd_div(nm2, two_prod(self.n as f64, dof)),
            _ => (self.m2() / dof, 0.0),
        }
    }

    /// M2 / (n − ddof), rounded once. NaN when n − ddof is not positive, the empty sample
    /// included.
    pub fn var(&self, ddof: u64) -> f64 {
        let v: (f64, f64) = self.var_pair(ddof);
        v.0 + v.1
    }

    /// √var, taken in double-double from the unrounded variance, so it too is rounded once
    /// rather than once for the variance and again for the root.
    pub fn std(&self, ddof: u64) -> f64 {
        let s: (f64, f64) = dd_sqrt(self.var_pair(ddof));
        s.0 + s.1
    }
}

/// The same numbers while they are still being collected: the resumable form of
/// `Moments`, so a LazyFrame can be folded one morsel at a time.
#[derive(Debug, Clone)]
struct MomentsAcc {
    order: Order,
    shift: f64,
    /// Public name of the function folding, for the error messages.
    caller: &'static str,
    n: u64,
    missing: u64,
    s1: FsumState,
    s2: FsumState,
    /// Smallest and largest kept value, rounded to f64. Min and max merge exactly, whatever
    /// the split.
    lo: f64,
    hi: f64,
    /// Set once a kept integer did not round-trip through f64: `lo` and `hi` are then rounded
    /// values, too coarse to decide that the sample is constant, so that is left to the sums.
    wide: bool,
}

impl MomentsAcc {
    fn new(order: Order, shift: f64, caller: &'static str) -> Self {
        Self {
            order,
            shift,
            caller,
            n: 0,
            missing: 0,
            s1: FsumState::default(),
            s2: FsumState::default(),
            lo: INFINITY,
            hi: NEG_INFINITY,
            wide: false,
        }
    }
}

/// One observation as an exact pair of doubles, x = h + l with h the nearest double to x.
/// A float is its own h. An integer beyond 2^53 also carries the l that a cast to f64 would
/// round away - |l| <= 2^10 for a 64-bit integer, more for a wider Python int - which is what
/// lets an Int64 column of nanosecond timestamps reduce exactly instead of on a 256-wide grid.
trait Obs: Copy + Send + Sync {
    fn split(self) -> (f64, f64);
}

impl Obs for f64 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        (self, 0.0)
    }
}

impl Obs for i64 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // |self − h| <= 2^10, so l is exact. `h as i64` is exact too, except when h rounded up
        // to 2^63, one past `i64::MAX`. Plain 64-bit casts: an `i128` one is a library call.
        let l: i64 = if h < 9_223_372_036_854_775_808.0 {
            self - h as i64
        } else {
            (self - i64::MAX) - 1
        };
        (h, l as f64)
    }
}

impl Obs for u64 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // As for `i64`, with 2^64 the one value of h past `u64::MAX`. The difference is within
        // ±2^10, so the wrapping subtraction read as an `i64` is exact.
        let l: i64 = if h < 18_446_744_073_709_551_616.0 {
            self.wrapping_sub(h as u64) as i64
        } else {
            self.wrapping_sub(u64::MAX) as i64 - 1
        };
        (h, l as f64)
    }
}

impl Obs for i128 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // As for `i64`, with 2^127 the one value of h past `i128::MAX`. The difference is an
        // integer below 2^75: exact as an f64 while |self| < 2^106, and rounded once beyond,
        // as for a Python int that wide (see `number_pair`).
        let l: i128 = if h < 170_141_183_460_469_231_731_687_303_715_884_105_728.0 {
            self - h as i128
        } else {
            (self - i128::MAX) - 1
        };
        (h, l as f64)
    }
}

impl Obs for u128 {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        let h: f64 = self as f64;
        // As for `u64`, with 2^128 the one value of h past `u128::MAX`; exact while
        // self < 2^106, as for `i128`.
        let l: i128 = if h < 340_282_366_920_938_463_463_374_607_431_768_211_456.0 {
            self.wrapping_sub(h as u128) as i128
        } else {
            self.wrapping_sub(u128::MAX) as i128 - 1
        };
        (h, l as f64)
    }
}

/// An item of a Python list already split into its pair (`Sample::Pairs`). `None` is a missing
/// observation, read as a NaN so that `admit` counts it exactly as it counts a null.
impl Obs for Option<(f64, f64)> {
    #[inline(always)]
    fn split(self) -> (f64, f64) {
        self.unwrap_or((NAN, 0.0))
    }
}

/// v − shift as an exact (hi, lo) pair. `zero` is `shift` being +0.0, the shift of every
/// descriptive reduction: v − 0 is v with no error term, so `two_sum` is skipped, and so is
/// the zero lo a bucket would otherwise receive every row - always the same slot, which
/// chains each iteration on the previous one's store.
#[inline(always)]
fn shifted(v: f64, shift: f64, zero: bool) -> (f64, f64) {
    if zero { (v, 0.0) } else { two_sum(v, -shift) }
}

/// Folds v − shift straight into the first accumulator. Used for short slices and the
/// multi-chunk fallback; longer slices go through `push_first_exp`.
///
/// d is kept as an exact (hi, lo) pair, so s1 holds the true Σd. A zero limb is skipped
/// (exact), and a non-finite d keeps its ±inf flag.
#[inline(always)]
fn push_first(s1: &mut FsumState, v: f64, shift: f64, zero: bool) {
    let (dh, dl): (f64, f64) = shifted(v, shift, zero);
    s1.update(dh);
    if dh.is_finite() && dl != 0.0 { s1.update(dl); }
}

/// `push_first` with the finite pieces sent to an exponent bucket. The caller must drain
/// `b1` into `s1`.
#[inline(always)]
fn push_first_exp(s1: &mut FsumState, b1: &mut ExpBuckets, v: f64, shift: f64, zero: bool) {
    let (dh, dl): (f64, f64) = shifted(v, shift, zero);
    if !dh.is_finite() {
        s1.update(dh);
        return;
    }
    // dh is finite, so dl is too. A zero adds nothing to a bucket, so only the lo an
    // unshifted fold knows to be zero is skipped.
    b1.add(dh);
    if !zero { b1.add(dl); }
}

/// Folds v − shift straight into the two accumulators. Used for short slices and the
/// multi-chunk fallback; longer slices go through `push_shifted_exp`.
///
/// No per-element rounding: d is kept as an exact (hi, lo) pair and d² is expanded exactly,
/// so s1 and s2 hold the true Σd and Σd². Zero limbs are skipped (exact). Non-finite pieces
/// fall back to the plain form so the ±inf flags keep their meaning.
#[inline(always)]
fn push_shifted(s1: &mut FsumState, s2: &mut FsumState, v: f64, shift: f64, zero: bool) {
    let (dh, dl): (f64, f64) = shifted(v, shift, zero);
    if !dh.is_finite() {
        s1.update(dh);
        s2.update(dh * dh);
        return;
    }
    s1.update(dh);
    if dl != 0.0 { s1.update(dl); }

    let (ph, pl): (f64, f64) = two_prod(dh, dh);
    if !ph.is_finite() {
        s2.update(ph);
        return;
    }
    s2.update(ph);
    if pl != 0.0 { s2.update(pl); }
    // Cross term and dl², only when the shift was inexact.
    if dl != 0.0 {
        let (ch, cl): (f64, f64) = two_prod(2.0 * dh, dl);
        s2.update(ch);
        if cl != 0.0 { s2.update(cl); }
        let (qh, ql): (f64, f64) = two_prod(dl, dl);
        s2.update(qh);
        if ql != 0.0 { s2.update(ql); }
    }
}

/// `push_shifted` with the finite pieces sent to exponent buckets instead of straight into
/// the accumulators: the same exact Σd and Σd², without the per-piece distillation loop.
/// Non-finite pieces still go to `FsumState::update`, so the ±inf flags keep their meaning.
/// The caller must drain `b1` into `s1` and `b2` into `s2`.
#[inline(always)]
fn push_shifted_exp(
    s1: &mut FsumState,
    s2: &mut FsumState,
    b1: &mut ExpBuckets,
    b2: &mut ExpBuckets,
    v: f64,
    shift: f64,
    zero: bool,
) {
    let (dh, dl): (f64, f64) = shifted(v, shift, zero);
    if !dh.is_finite() {
        s1.update(dh);
        s2.update(dh * dh);
        return;
    }
    // dh is finite, so dl is too. A zero adds nothing to a bucket, so only the lo an
    // unshifted fold knows to be zero is skipped.
    b1.add(dh);
    if !zero { b1.add(dl); }

    let (ph, pl): (f64, f64) = two_prod(dh, dh);
    if !ph.is_finite() {
        s2.update(ph);
        return;
    }
    b2.add(ph);
    b2.add(pl);
    // Cross term and dl², only when the shift was inexact. |dh| < 1.4e154 here, so 2·dh
    // stays finite. dl² is split like every other square: rounded, it would be off by up to
    // 2^-159·dh² per row, an error n·M2's cancellation could amplify for an extreme t.
    if dl != 0.0 {
        let (ch, cl): (f64, f64) = two_prod(2.0 * dh, dl);
        b2.add(ch);
        b2.add(cl);
        let (qh, ql): (f64, f64) = two_prod(dl, dl);
        b2.add(qh);
        b2.add(ql);
    }
}

/// The products `push_tail` adds to Σd²: 2·dh·l, 2·dl·l (when the shift was inexact) and l²,
/// each split exactly by `two_prod`. `None` when one leaves the range of `f64`.
#[inline(always)]
fn tail_products(dh: f64, dl: f64, l: f64) -> Option<[(f64, f64); 3]> {
    let pieces: [(f64, f64); 3] = [
        two_prod(2.0 * dh, l),
        if dl != 0.0 { two_prod(2.0 * dl, l) } else { (0.0, 0.0) },
        two_prod(l, l),
    ];
    pieces.iter().all(|&(p, _): &(f64, f64)| p.is_finite()).then_some(pieces)
}

/// What `push_shifted` left out of x = h + l: Σd gains l, and Σd² gains
/// (d + l)² − d² = 2·d·l + l², with d = h − shift as the exact pair (dh, dl). Every product
/// is split by `two_prod`, so the tail is exact however wide l is. Once d² has left the range
/// of `f64`, `push_shifted` has already flagged the infinity and no finite tail can change
/// that total, so it is skipped. A tail product that leaves the range cannot be written as
/// finite pieces either, and is reported the way an overflowing bucket total is.
#[inline(always)]
fn push_tail(s1: &mut FsumState, s2: &mut FsumState, h: f64, l: f64, shift: f64, zero: bool) {
    s1.update(l);
    let (dh, dl): (f64, f64) = shifted(h, shift, zero);
    if !(dh * dh).is_finite() {
        return;
    }
    match tail_products(dh, dl, l) {
        Some(pieces) => {
            for (p, q) in pieces {
                if p != 0.0 { s2.update(p); }
                if q != 0.0 { s2.update(q); }
            }
        }
        None => s2.mark_overflow(),
    }
}

/// `push_tail` with the finite pieces sent to exponent buckets. The caller must drain `b1`
/// into `s1` and `b2` into `s2`.
#[inline(always)]
fn push_tail_exp(
    s2: &mut FsumState,
    b1: &mut ExpBuckets,
    b2: &mut ExpBuckets,
    h: f64,
    l: f64,
    shift: f64,
    zero: bool,
) {
    b1.add(l);
    let (dh, dl): (f64, f64) = shifted(h, shift, zero);
    if !(dh * dh).is_finite() {
        return;
    }
    match tail_products(dh, dl, l) {
        // A zero adds nothing to a bucket, so the unused middle piece needs no skip.
        Some(pieces) => {
            for (p, q) in pieces {
                b2.add(p);
                b2.add(q);
            }
        }
        None => s2.mark_overflow(),
    }
}

/// n·M2 = n·Σd² − (Σd)², formed from the partials of the two exact sums before either is
/// rounded. Every product is split by `two_prod` and every piece summed by `FsumState`, so the
/// total is exact and is rounded only by `finish_pair`. The one exception is a partial product
/// in the subnormal range, whose `two_prod` error term is itself rounded: an absolute error
/// below ~1e-292 that only a variance of that size could notice.
///
/// `None` when a sum is not finite, or a product or the total leaves the range of `f64`.
fn exact_nm2(s1: &FsumState, s2: &FsumState, n: u64) -> Option<(f64, f64)> {
    let (p1, p2): (&[f64], &[f64]) = (s1.exact_partials()?, s2.exact_partials()?);
    let n: f64 = n as f64;
    let mut acc: FsumState = FsumState::new();
    let mut add = |(h, l): (f64, f64), sign: f64| -> Option<()> {
        if !h.is_finite() {
            return None;
        }
        acc.update(sign * h);
        if l != 0.0 { acc.update(sign * l); }
        Some(())
    };

    for &p in p2 {
        add(two_prod(n, p), 1.0)?;
    }
    // (Σp)² = Σp_i² + Σ_{i<j} 2·p_i·p_j. The doubling is exact unless it overflows, which
    // `add` reports like any other product that leaves the range.
    for (i, &a) in p1.iter().enumerate() {
        add(two_prod(a, a), -1.0)?;
        for &b in &p1[i + 1..] {
            add(two_prod(2.0 * a, b), -1.0)?;
        }
    }

    let nm2: (f64, f64) = acc.finish_pair().ok()?;
    // Never negative in exact arithmetic (Cauchy-Schwarz); only a subnormal product could
    // nudge it below zero.
    Some(if nm2.0 < 0.0 { (0.0, 0.0) } else { nm2 })
}

/// The smallest and largest kept value of an integer column, `None` when every row is null.
/// One pass, split like `misc::fsum`'s integer sum: min and max are exact and order-free, so
/// chunks and rayon tasks combine in any order.
fn int_min_max<T>(ca: &ChunkedArray<T>) -> Option<(T::Native, T::Native)>
where
    T: PolarsNumericType,
    T::Native: Ord,
{
    type Span<X> = Option<(X, X)>;
    let merge = |a: Span<T::Native>, b: Span<T::Native>| -> Span<T::Native> {
        match (a, b) {
            (Some((l1, h1)), Some((l2, h2))) => Some((l1.min(l2), h1.max(h2))),
            (a, None) => a,
            (None, b) => b,
        }
    };
    let scan = |vals: &[T::Native]| -> Span<T::Native> {
        let (&first, rest): (&T::Native, &[T::Native]) = vals.split_first()?;
        Some(rest.iter().fold((first, first), |(lo, hi), &x| (lo.min(x), hi.max(x))))
    };

    if ca.null_count() > 0 {
        return ca.iter().flatten().fold(None, |acc, x| merge(acc, Some((x, x))));
    }
    ca.downcast_iter()
        .map(|arr| {
            let vals: &[T::Native] = arr.values();
            let grain: usize = fsum_grain(vals.len());
            if vals.len() <= grain {
                scan(vals)
            } else {
                vals.par_chunks(grain).map(scan).reduce(|| None, merge)
            }
        })
        .fold(None, merge)
}

/// Arrow's validity bitmap for one slice: bit `off + i` of `bytes` is set when row `i` holds a
/// value and clear when it is null (least-significant bit first). Plain bytes plus an offset,
/// so it is `Copy + Send + Sync` and can be re-based per rayon chunk without touching the bitmap.
#[derive(Clone, Copy)]
struct Validity<'a> {
    bytes: &'a [u8],
    off: usize,
}

impl Validity<'_> {
    #[inline(always)]
    fn is_set(self, i: usize) -> bool {
        let bit: usize = self.off + i;
        (self.bytes[bit >> 3] >> (bit & 7)) & 1 == 1
    }

    /// The same bitmap, seen from row `start` onwards.
    #[inline(always)]
    fn at(self, start: usize) -> Self {
        Validity { bytes: self.bytes, off: self.off + start }
    }
}

impl MomentsAcc {
    /// Row bookkeeping shared by every loop: skips a null (already counted from
    /// `null_count()`), counts a NaN as missing, and otherwise counts the row and widens the
    /// min/max. Returns true when the value should be folded.
    #[inline(always)]
    fn admit(&mut self, valid: Option<Validity<'_>>, i: usize, v: f64) -> bool {
        if let Some(m) = valid {
            if !m.is_set(i) {
                return false;
            }
        }
        if v.is_nan() {
            self.missing += 1;
            return false;
        }
        self.n += 1;
        self.lo = self.lo.min(v);
        self.hi = self.hi.max(v);
        true
    }

    /// Folds one slice into this accumulator, skipping the rows `valid` marks as null. This is
    /// the whole per-row loop, written once per `Order`, with the match outside the loop.
    /// `#[inline(always)]` so each caller below gets its own copy, compiled with that
    /// caller's target features. For an f64 slice `split` returns a literal zero tail, so
    /// every `l != 0.0` branch compiles away.
    #[inline(always)]
    fn fold_slice_generic<X: Obs>(&mut self, vals: &[X], valid: Option<Validity<'_>>) {
        let shift: f64 = self.shift;
        let zero: bool = shift.to_bits() == 0;
        // Short slice: the bucket tables cost more to set up than they save.
        let bucketed: bool = vals.len() >= FSUM_BUCKET_MIN_ROWS;
        match (self.order, bucketed) {
            (Order::Count, _) => {
                for (i, &x) in vals.iter().enumerate() {
                    self.admit(valid, i, x.split().0);
                }
            }
            (Order::First, false) => {
                for (i, &x) in vals.iter().enumerate() {
                    let (h, l): (f64, f64) = x.split();
                    if self.admit(valid, i, h) {
                        push_first(&mut self.s1, h, shift, zero);
                        if l != 0.0 {
                            self.wide = true;
                            self.s1.update(l);
                        }
                    }
                }
            }
            (Order::First, true) => {
                let mut b1: ExpBuckets = ExpBuckets::new();
                for (i, &x) in vals.iter().enumerate() {
                    let (h, l): (f64, f64) = x.split();
                    if self.admit(valid, i, h) {
                        push_first_exp(&mut self.s1, &mut b1, h, shift, zero);
                        if l != 0.0 {
                            self.wide = true;
                            b1.add(l);
                        }
                    }
                }
                b1.drain_into(&mut self.s1);
            }
            (Order::Second, false) => {
                for (i, &x) in vals.iter().enumerate() {
                    let (h, l): (f64, f64) = x.split();
                    if self.admit(valid, i, h) {
                        push_shifted(&mut self.s1, &mut self.s2, h, shift, zero);
                        if l != 0.0 {
                            self.wide = true;
                            push_tail(&mut self.s1, &mut self.s2, h, l, shift, zero);
                        }
                    }
                }
            }
            (Order::Second, true) => {
                let mut b1: ExpBuckets = ExpBuckets::new();
                let mut b2: ExpBuckets = ExpBuckets::new();
                for (i, &x) in vals.iter().enumerate() {
                    let (h, l): (f64, f64) = x.split();
                    if self.admit(valid, i, h) {
                        push_shifted_exp(&mut self.s1, &mut self.s2, &mut b1, &mut b2, h, shift, zero);
                        if l != 0.0 {
                            self.wide = true;
                            push_tail_exp(&mut self.s2, &mut b1, &mut b2, h, l, shift, zero);
                        }
                    }
                }
                b1.drain_into(&mut self.s1);
                b2.drain_into(&mut self.s2);
            }
        }
    }

    /// The same loop, compiled with FMA so `two_prod`'s `mul_add` becomes an inline `vfmadd`
    /// instead of a call into libm's `fma`. Exact either way, so the results are bit-identical.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fold_slice_fma<X: Obs>(&mut self, vals: &[X], valid: Option<Validity<'_>>) {
        self.fold_slice_generic(vals, valid)
    }

    /// Picks the fastest build of the loop this CPU can run. Detection is cached by std,
    /// so each call costs about one atomic load.
    #[inline]
    fn fold_slice<X: Obs>(&mut self, vals: &[X], valid: Option<Validity<'_>>) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both features were detected on this CPU just above.
            unsafe { self.fold_slice_fma(vals, valid) };
            return;
        }
        self.fold_slice_generic(vals, valid)
    }

    /// Absorbs another chunk's totals. Every piece merges exactly: counts add, min and max
    /// combine, and `FsumState::merge` never rounds.
    fn absorb(&mut self, other: &MomentsAcc) {
        self.n += other.n;
        self.missing += other.missing;
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
        self.wide |= other.wide;
        self.s1.merge(&other.s1);
        self.s2.merge(&other.s2);
    }

    /// Adds one column - or one streamed batch of one column - into the running totals,
    /// subtracting `shift` from every value first. Rejects a non-numeric column, counts
    /// nulls and NaNs as missing, and splits across threads once the column is long
    /// enough to pay for it.
    ///
    /// A NaN must never reach `FsumState` or `ExpBuckets`. In `FsumState` it latches the
    /// accumulator, and `extend` stops pulling from the iterator on it, which would silently
    /// truncate the sum; in `ExpBuckets` its exponent bits would be read as a finite value.
    /// NaNs are counted as missing here and never folded.
    fn fold(&mut self, s: &Series) -> PolarsResult<()> {
        if !s.dtype().is_primitive_numeric() {
            polars_bail!(
                InvalidOperation:
                "{} expected a numeric column, got '{}' of dtype {}", self.caller, s.name(), s.dtype()
            );
        }

        // `len` reads the counts alone: no cast and no per-row loop. Only a float column can
        // hold a NaN, and `num_trues` skips the null slots, whose values are undefined.
        if self.order == Order::Count {
            let nulls: usize = s.null_count();
            let nans: usize = if s.dtype().is_float() { s.is_nan()?.num_trues() } else { 0 };
            self.missing += (nulls + nans) as u64;
            self.n += (s.len() - nulls - nans) as u64;
            return Ok(());
        }

        // An integer beyond 2^53 does not survive a cast to f64, so the 64- and 128-bit dtypes
        // fold from their own values; every other numeric dtype casts to f64 exactly. A plain
        // sum of them - `sum` and `mean` - takes `misc::fsum`'s integer path, so the two agree
        // on every integer column; the shifted and second-order folds split each value instead.
        let plain_sum: bool = self.order == Order::First && self.shift.to_bits() == 0;
        match s.dtype() {
            DataType::Int64 if plain_sum => self.fold_int(s.i64()?),
            DataType::UInt64 if plain_sum => self.fold_int(s.u64()?),
            DataType::Int128 if plain_sum => self.fold_int(s.i128()?),
            DataType::UInt128 if plain_sum => self.fold_int(s.u128()?),
            DataType::Int64 => self.fold_ca(&*s.i64()?.rechunk()),
            DataType::UInt64 => self.fold_ca(&*s.u64()?.rechunk()),
            DataType::Int128 => self.fold_ca(&*s.i128()?.rechunk()),
            DataType::UInt128 => self.fold_ca(&*s.u128()?.rechunk()),
            _ => self.fold_ca(&<f64 as BroadcastIn>::to_ca(s)?),
        }
    }

    /// `fold` for an integer column under `Order::First` with a zero shift. The sum is
    /// `misc::fsum`'s own: each value is kept as two integer halves rather than split into
    /// doubles, so nothing is rounded however wide the integer, 128 bits included.
    ///
    /// Only the min and max are split, to keep `uniform` decided as `fold_slice` decides it:
    /// `lo` and `hi` take their nearest doubles, and `wide` is set when either is not exact.
    /// While both are exact, `lo == hi` across every batch still means one value, because the
    /// overall min and max are among them.
    fn fold_int<T>(&mut self, ca: &ChunkedArray<T>) -> PolarsResult<()>
    where
        T: PolarsNumericType,
        T::Native: IntHalves + Obs + Ord,
    {
        let nulls: usize = ca.null_count();
        self.missing += nulls as u64;
        self.n += (ca.len() - nulls) as u64;
        if let Some((min, max)) = int_min_max(ca) {
            let (min_h, min_l): (f64, f64) = min.split();
            let (max_h, max_l): (f64, f64) = max.split();
            self.lo = self.lo.min(min_h);
            self.hi = self.hi.max(max_h);
            self.wide |= min_l != 0.0 || max_l != 0.0;
        }
        fsum_int_into(&mut self.s1, ca);
        Ok(())
    }

    /// Folds one contiguous slice. A short one folds straight into `self`. A long one splits:
    /// rayon may schedule it any way it likes, because an exact merge cannot be changed by the
    /// partition. The grain is `fsum`'s, so a huge column queues a bounded number of
    /// accumulators.
    fn fold_vals<X: Obs>(&mut self, vals: &[X], valid: Option<Validity<'_>>) {
        let grain: usize = fsum_grain(vals.len());
        if vals.len() <= grain {
            self.fold_slice(vals, valid);
            return;
        }
        let (order, shift, caller): (Order, f64, &'static str) =
            (self.order, self.shift, self.caller);
        let parts: Vec<MomentsAcc> = vals
            .par_chunks(grain)
            .enumerate()
            .map(|(c, chunk): (usize, &[X])| {
                let mut part: MomentsAcc = MomentsAcc::new(order, shift, caller);
                part.fold_slice(chunk, valid.map(|m: Validity<'_>| m.at(c * grain)));
                part
            })
            .collect();
        for part in &parts {
            self.absorb(part);
        }
    }

    /// `fold` past the dtype screen, for a column already rechunked to one array of `X`.
    fn fold_ca<T>(&mut self, ca: &ChunkedArray<T>) -> PolarsResult<()>
    where
        T: PolarsNumericType,
        T::Native: Obs,
    {
        let nulls: usize = ca.null_count();
        self.missing += nulls as u64;

        // After the rechunk there is one array. Its values form one contiguous slice
        // whether or not it holds nulls, and the validity bitmap marks the real slots.
        if ca.chunks().len() == 1 {
            let arr = ca.downcast_iter().next().expect("one chunk after rechunk");
            let vals: &[T::Native] = arr.values();
            let valid: Option<Validity<'_>> = if nulls == 0 {
                None
            } else {
                arr.validity().map(|bm| {
                    let (bytes, off, _len): (&[u8], usize, usize) = bm.as_slice();
                    Validity { bytes, off }
                })
            };

            self.fold_vals(vals, valid);
            return Ok(());
        }

        // Unreachable after the rechunk. Kept so that an input with several chunks is
        // still folded in full rather than truncated.
        let zero: bool = self.shift.to_bits() == 0;
        for x in ca.iter().flatten() {
            let (v, l): (f64, f64) = x.split();
            if v.is_nan() {
                self.missing += 1;
                continue;
            }
            self.n += 1;
            self.lo = self.lo.min(v);
            self.hi = self.hi.max(v);
            self.wide |= l != 0.0;
            match self.order {
                Order::Count => {}
                Order::First => {
                    push_first(&mut self.s1, v, self.shift, zero);
                    if l != 0.0 { self.s1.update(l); }
                }
                Order::Second => {
                    push_shifted(&mut self.s1, &mut self.s2, v, self.shift, zero);
                    if l != 0.0 {
                        push_tail(&mut self.s1, &mut self.s2, v, l, self.shift, zero);
                    }
                }
            }
        }
        Ok(())
    }

    /// Closes the accumulator and rounds the exact sums to (hi, lo) pairs. A sum that
    /// overflowed is an `Overflow` error here, not a silently infinite answer later; each
    /// caller decides whether that raises or nulls one cell.
    fn finish(&self) -> PMFResult<Moments> {
        Ok(Moments {
            order: self.order,
            n: self.n,
            s1: self.s1.finish_pair()?,
            s2: self.s2.finish_pair()?,
            nm2: if self.order == Order::Second {
                exact_nm2(&self.s1, &self.s2, self.n)
            } else {
                None
            },
            missing: self.missing,
            // The finite guard keeps an all-infinity column on its documented NaN path; a
            // `wide` column's min and max are rounded, so its spread is left to the exact sums.
            uniform: (self.n > 0 && !self.wide && self.lo == self.hi && self.lo.is_finite())
                .then_some(self.lo),
            shift: self.shift,
        })
    }
}

/// Fold-and-finish in one call, for a column that arrives whole. The eager paths and the
/// expression plugins all enter the accumulator through here, so none can drift from
/// the streamed path.
///
/// Two failure kinds, two channels, as in `misc::fsum`: the outer `PolarsResult` is a
/// wrong dtype, the inner `PMFResult` an overflowing sum.
pub fn series_moments(
    s: &Series,
    shift: f64,
    order: Order,
    caller: &'static str,
) -> PolarsResult<PMFResult<Moments>> {
    let mut acc: MomentsAcc = MomentsAcc::new(order, shift, caller);
    acc.fold(s)?;
    Ok(acc.finish())
}

/// Fold-and-finish for a Python list kept as exact pairs (`Sample::Pairs`). There is no dtype
/// to reject, so the only failure is an overflowing sum.
fn pairs_moments(
    pairs: &[Option<(f64, f64)>],
    shift: f64,
    order: Order,
    caller: &'static str,
) -> PMFResult<Moments> {
    let mut acc: MomentsAcc = MomentsAcc::new(order, shift, caller);
    acc.fold_vals(pairs, None);
    acc.finish()
}

/// The sample, resolved to something that can be reduced once the shifts are known.
///
/// Two phases are needed because a test's shift can be a parameter: the column count has
/// to be read first so the parameter can broadcast, and only then can the data be folded.
pub enum Sample {
    /// A list, an iterable or a `pl.Series` - already one materialised column.
    Column(Series),

    /// A list or an iterable holding a number no `f64` column can: an integer beyond 2^53,
    /// possibly beside floats or beyond 64 bits. Each item is kept as its exact pair
    /// (see `number_pair`), `None` for a missing one.
    Pairs(Vec<Option<(f64, f64)>>),

    /// A `pl.DataFrame` - k columns already in memory, folded one per thread.
    Frame(DataFrame),

    /// Still unevaluated. Held unbound so `Sample` needs no lifetime parameter.
    Lazy(Py<PyAny>),
}

impl Sample {
    /// Whether the input was a single column - a list, an iterable or a `pl.Series` - which a
    /// reduction answers with a scalar rather than a one-row frame.
    pub fn is_column(&self) -> bool {
        matches!(self, Sample::Column(_) | Sample::Pairs(_))
    }
}

/// Works out which of the accepted inputs `a` actually is, and returns the column names
/// together with a handle the second phase can fold.
///
/// Phase one: the column names, and a handle to fold later. Takes no `Python` token -
/// every operation here goes through `a`, which already carries one.
pub fn sample_from(a: &Bound<'_, PyAny>, caller: &str) -> PyResult<(Vec<PlSmallStr>, Sample)> {
    let frame_names = |df: &DataFrame| -> Vec<PlSmallStr> {
        df.columns().iter().map(|c: &Column| c.as_materialized_series().name().clone()).collect()
    };

    // The probe order is `misc::fsum`'s: a bare list must not pay for two failed frame
    // probes, each of which raises and discards an `AttributeError`.
    if let Ok(list) = a.cast::<PyList>() {
        return Ok((vec![PlSmallStr::from_static("a")], list_sample(list.iter().map(Ok))?));
    }

    if let Ok(s) = a.extract::<PySeries>() {
        let name: PlSmallStr = if s.0.name().is_empty() {
            PlSmallStr::from_static("a")
        } else {
            s.0.name().clone()
        };
        return Ok((vec![name], Sample::Column(s.0)));
    }

    if let Ok(df) = a.extract::<PyDataFrame>() {
        return Ok((frame_names(&df.0), Sample::Frame(df.0)));
    }

    if a.hasattr("_ldf")? {
        // Names and dtypes from a zero-row collect: a predicate can filter every row away
        // and the result must still be one row per column, and a wrong dtype has to raise
        // before any data is read.
        let head: DataFrame = a
            .call_method1("limit", (0,))?
            .call_method0("collect")?
            .extract::<PyDataFrame>()?
            .0;
        for c in head.columns() {
            let s: &Series = c.as_materialized_series();
            if !s.dtype().is_primitive_numeric() {
                return Err(PMFError::value(format!(
                    "{caller} expected a numeric column, got '{}' of dtype {}",
                    s.name(), s.dtype()
                )).into());
            }
        }
        return Ok((frame_names(&head), Sample::Lazy(a.clone().unbind())));
    }

    Ok((vec![PlSmallStr::from_static("a")], list_sample(PyIterator::from_object(a)?)?))
}

/// Phase two: fold, one shift per column, up to `order`. Sends each `Sample` variant down
/// its own route - a single column straight through, a frame column-per-thread, a
/// LazyFrame batch by batch - and releases the GIL for all three.
///
/// A wrong dtype fails the call (`ValueError`); an overflowing sum is left in its column's
/// slot for the caller to raise or null.
pub fn reduce(
    py: Python<'_>,
    sample: &Sample,
    shifts: &[f64],
    order: Order,
    caller: &'static str,
) -> PyResult<Vec<PMFResult<Moments>>> {
    match sample {
        Sample::Column(s) => Ok(vec![
            py.detach(|| in_pool(|| series_moments(s, shifts[0], order, caller)))
                .map_err(polars_value_err)?
        ]),
        Sample::Pairs(p) => Ok(vec![
            py.detach(|| in_pool(|| pairs_moments(p, shifts[0], order, caller)))
        ]),
        Sample::Frame(df) => py
            .detach(|| -> PolarsResult<Vec<PMFResult<Moments>>> {
                in_pool(|| {
                    df.columns()
                        .par_iter()
                        .zip(shifts.par_iter())
                        .map(|(c, &shift)| {
                            series_moments(c.as_materialized_series(), shift, order, caller)
                        })
                        .collect()
                })
            })
            .map_err(polars_value_err),
        Sample::Lazy(obj) => lazy_reduce(py, obj.bind(py), shifts, order, caller),
    }
}

/// Folds a LazyFrame one morsel at a time, so the data is never materialised.
///
/// Pulls streaming batches out of the query and folds each into the per-column
/// accumulators, so peak memory is one batch rather than the whole result. A batch holds
/// about `FSUM_BATCH_VALUES` values across all columns, and never fewer than
/// `FSUM_BATCH_MIN_ROWS` rows, so a frame wider than that many columns gets more.
///
/// `maintain_order` stays on. The *value* does not depend on it - exact sums are
/// order-independent - but whether an overflow is reported can: bucket totals are formed
/// per batch and per chunk, so it depends on which rows land together. Row order keeps
/// even that reproducible.
fn lazy_reduce(
    py: Python<'_>,
    lf: &Bound<'_, PyAny>,
    shifts: &[f64],
    order: Order,
    caller: &'static str,
) -> PyResult<Vec<PMFResult<Moments>>> {
    let mut accs: Vec<MomentsAcc> = shifts
        .iter()
        .map(|&shift: &f64| MomentsAcc::new(order, shift, caller))
        .collect();

    let fold_frame = |accs: &mut Vec<MomentsAcc>, df: DataFrame| -> PyResult<()> {
        py.detach(|| -> PolarsResult<()> {
            in_pool(|| {
                accs.par_iter_mut()
                    .zip(df.columns().par_iter())
                    .try_for_each(|(acc, c)| acc.fold(c.as_materialized_series()))
            })
        })
        .map_err(polars_value_err)
    };

    if lf.hasattr("collect_batches")? {
        // Sized in values, not rows: `collect_batches` buffers `chunk_size` rows of every
        // column before handing a batch over, so a fixed row count would hold
        // width x 8 MiB at once. The floor keeps each slice on the bucketed path and
        // bounds the batch count.
        let rows: usize = (FSUM_BATCH_VALUES / shifts.len().max(1)).max(FSUM_BATCH_MIN_ROWS);
        let kwargs: Bound<'_, PyDict> = PyDict::new(py);
        kwargs.set_item("engine", "streaming")?;
        kwargs.set_item("maintain_order", true)?;
        kwargs.set_item("chunk_size", rows)?;
        let batches: Bound<'_, PyAny> = lf.call_method("collect_batches", (), Some(&kwargs))?;
        for batch in PyIterator::from_object(&batches)? {
            fold_frame(&mut accs, batch?.extract::<PyDataFrame>()?.0)?;
        }
    } else {
        // If collect_batches is unavailable in the installed version of polars, then
        // return an error instead of attempting to fully materialise the LazyFrame
        return Err(PMFError::runtime(format!(
            "{caller} needs LazyFrame.collect_batches to reduce a query without \
             materialising it; this polars build does not provide it."
        )).into());
    }

    Ok(accs.iter().map(MomentsAcc::finish).collect())
}

/// Splits one Python number into its exact pair (h, l): x = h + l, h the nearest double.
///
/// A float is its own h. An integer - a Python int, a bool, a NumPy integer: anything with
/// `__index__` - is split through `Obs` when it fits 64 bits, and in Python's own integers
/// when it does not, so l is exact for any |x| < 2^106 and rounded once beyond. Anything
/// else is read as `float(x)` would read it.
pub(crate) fn number_pair(obj: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    // The exact type only: a float subclass (a NumPy float64, say) takes the generic route
    // below to the same value, and the cheaper test keeps an int list off a subtype walk.
    if obj.is_exact_instance_of::<PyFloat>() {
        return Ok((obj.extract::<f64>()?, 0.0));
    }
    // A plain int that fits 64 bits - nearly every integer a list holds - needs no type probe.
    if obj.is_exact_instance_of::<PyInt>() {
        if let Ok(i) = obj.extract::<i64>() {
            return Ok(i.split());
        }
    }
    // SAFETY: `obj` is a live object for the whole call. `PyIndex_Check` only reads its type
    // slots and never raises, unlike a failed integer extraction.
    if unsafe { pyo3::ffi::PyIndex_Check(obj.as_ptr()) } == 0 {
        return Ok((obj.extract::<f64>()?, 0.0));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(i.split());
    }
    if let Ok(u) = obj.extract::<u64>() {
        return Ok(u.split());
    }
    // Wider than 64 bits. float(x) is correctly rounded (and an OverflowError past
    // `f64::MAX`, as before), and x − int(h) is exact in Python's integers before its one
    // conversion.
    let h: f64 = obj.extract::<f64>()?;
    let rest: Bound<'_, PyAny> = obj.sub(PyFloat::new(obj.py(), h).call_method0("__int__")?)?;
    Ok((h, rest.extract::<f64>()?))
}

/// Turns a Python list or iterable into the sample `reduce` folds, so that a list reduces
/// through exactly the same kernel a `pl.Series` does and the two cannot disagree.
///
/// Every item is split into its exact pair first (`number_pair`), so neither an integer
/// beyond 2^53 nor a float beside it is rounded to make the list fit one dtype. When no item
/// needed a second piece - floats, and integers up to 2^53 - the list is the plain `Float64`
/// column it always was; otherwise it is kept as the pairs themselves.
fn list_sample<'py>(
    items: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
) -> PyResult<Sample> {
    let mut hi: Vec<Option<f64>> = Vec::new();
    // The second pieces, allocated only once one is not zero: a list of floats and small
    // integers never pays for them.
    let mut lo: Option<Vec<f64>> = None;
    for item in items {
        let obj: Bound<'_, PyAny> = item?;
        // `None` is a missing observation, exactly like a Polars null.
        if obj.is_none() {
            hi.push(None);
            if let Some(lo) = lo.as_mut() { lo.push(0.0); }
            continue;
        }
        let (h, l): (f64, f64) = number_pair(&obj)?;
        if l != 0.0 && lo.is_none() {
            lo = Some(vec![0.0; hi.len()]);
        }
        hi.push(Some(h));
        if let Some(lo) = lo.as_mut() { lo.push(l); }
    }
    Ok(match lo {
        None => Sample::Column(
            Float64Chunked::from_iter_options(PlSmallStr::from_static("a"), hi.into_iter())
                .into_series(),
        ),
        Some(lo) => Sample::Pairs(
            hi.into_iter()
                .zip(lo)
                .map(|(h, l): (Option<f64>, f64)| h.map(|h: f64| (h, l)))
                .collect(),
        ),
    })
}
