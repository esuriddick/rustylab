//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList};
use pyo3_polars::{PyDataFrame, PySeries};
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use core::f64::{INFINITY, NAN, NEG_INFINITY};
use polars::prelude::*;
use serde::Deserialize;
use rayon::prelude::*;
use crate::constants::{FSUM_BATCH_VALUES, FSUM_BATCH_MIN_ROWS, FSUM_BUCKET_MIN_ROWS};
use crate::misc::fsum::{fsum_grain, ExpBuckets, FsumState};
use crate::stats::t::{cdf, isf, ppf, sf};
use crate::utils::{polars_value_err, BroadcastIn, in_pool, two_sum, two_prod, dd_div, dd_mul, dd_sub};

//-----------------------------------------------------------------------------#
// ---- ONE-SAMPLE T-TEST
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// Parameter 'alternative' -> Which tail the alternative hypothesis occupies.
///
/// Is the sample mean merely different from `popmean` (`TwoSided`), or specifically
/// below it (`Less`) or above it (`Greater`)? The choice decides both which tail
/// the p-value is read from and whether the interval is two- or one-sided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alternative {
    TwoSided,
    Less,
    Greater,
}

impl Alternative {
    /// Turns the Python string into the enum, and rejects anything else with a message
    /// naming the three spellings that are accepted.
    /// 
    /// Named `from_name` rather than `from_str` so that it cannot be confused with, or
    /// shadowed by, `std::str::FromStr::from_str`.
    pub fn from_name(s: &str) -> PMFResult<Self> {
        match s {
            "two-sided" => Ok(Alternative::TwoSided)
            ,"less" => Ok(Alternative::Less)
            ,"greater" => Ok(Alternative::Greater)
            ,other => Err(PMFError::value(format!(
                "Parameter 'alternative' must be one of 'two-sided', 'less' or 'greater', got '{other}'."
            ))),
        }
    }
}

/// Parameter 'nan_policy' -> What to do with a missing observation.
/// 
/// `Propagate` refuses to guess and returns an all-NaN result; `Omit` drops the missing
/// values and tests whatever is left; `Raise` treats them as a caller error and fails.
/// 
/// Polars has two spellings of "missing" where SciPy has one: a `null` and a float `NaN`.
/// Both are treated identically here, and both are governed by this policy.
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

/// Everything one column contributes to a test: exact shifted power sums, how many
/// observations were missing, and whether every kept observation was the same value.
/// 
/// These few numbers are all the test itself needs, which is why the counting pass and
/// the arithmetic pass can be separated: this is the boundary between them.
///
/// The sums are taken about `popmean` and accumulated exactly: a long slice through
/// `ExpBuckets`, whose totals are then handed to `FsumState`, and a short one straight into
/// `FsumState`. The value is the correctly-rounded exact total whatever order the input
/// arrived in. That is what makes the result reproducible: it cannot depend on how many
/// threads ran, how Polars split the scan, or which morsel landed first.
#[derive(Debug, Clone, Copy)]
pub struct ColumnStats {
    pub n: u64,

    /// Σ(x − popmean), the exact total as a (hi, lo) pair.
    pub s1: (f64, f64),

    /// Σ(x − popmean)², the exact total as a (hi, lo) pair.
    pub s2: (f64, f64),

    pub missing: u64,

    /// `Some(v)` when every kept observation was the same finite value `v`, so the sample
    /// variance is exactly zero. Decided from the min and max, never from the cancelled sums.
    pub uniform: Option<f64>,
}

/// The same numbers while they are still being collected: the resumable form of
/// `ColumnStats`, so a LazyFrame can be folded one morsel at a time.
#[derive(Debug, Clone)]
struct ColumnAcc {
    n: u64,
    missing: u64,
    s1: FsumState,
    s2: FsumState,
    /// Smallest and largest kept value. Min and max merge exactly, whatever the split.
    lo: f64,
    hi: f64,
}

impl Default for ColumnAcc {
    fn default() -> Self {
        Self {
            n: 0,
            missing: 0,
            s1: FsumState::default(),
            s2: FsumState::default(),
            lo: INFINITY,
            hi: NEG_INFINITY,
        }
    }
}

/// Folds v − shift straight into the two accumulators. Used for short slices and the
/// multi-chunk fallback; longer slices go through `push_shifted_exp`.
///
/// No per-element rounding: d is kept as an exact (hi, lo) pair and d² is expanded exactly,
/// so s1 and s2 hold the true Σd and Σd². Zero limbs are skipped (exact). Non-finite pieces
/// fall back to the plain form so the ±inf flags keep their meaning.
#[inline(always)]
fn push_shifted(s1: &mut FsumState, s2: &mut FsumState, v: f64, shift: f64) {
    let (dh, dl): (f64, f64) = two_sum(v, -shift);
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
    if dl != 0.0 {
        let (ch, cl): (f64, f64) = two_prod(2.0 * dh, dl);
        s2.update(ch);
        if cl != 0.0 { s2.update(cl); }
        s2.update(dl * dl);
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
) {
    let (dh, dl): (f64, f64) = two_sum(v, -shift);
    if !dh.is_finite() {
        s1.update(dh);
        s2.update(dh * dh);
        return;
    }
    // dh is finite, so dl is too. A zero adds nothing to a bucket, so no skip is needed.
    b1.add(dh);
    b1.add(dl);

    let (ph, pl): (f64, f64) = two_prod(dh, dh);
    if !ph.is_finite() {
        s2.update(ph);
        return;
    }
    b2.add(ph);
    b2.add(pl);
    // Cross term and dl², only when the shift was inexact. |dh| < 1.4e154 here, so 2·dh
    // stays finite.
    if dl != 0.0 {
        let (ch, cl): (f64, f64) = two_prod(2.0 * dh, dl);
        b2.add(ch);
        b2.add(cl);
        b2.add(dl * dl);
    }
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

impl ColumnAcc {
    /// Row bookkeeping shared by both loops: skips a null (already counted from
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
    /// the whole per-row loop, written once. `#[inline(always)]` so each caller below gets its
    /// own copy, compiled with that caller's target features.
    #[inline(always)]
    fn fold_slice_generic(&mut self, vals: &[f64], valid: Option<Validity<'_>>, shift: f64) {
        // Short slice: the bucket tables cost more to set up than they save.
        if vals.len() < FSUM_BUCKET_MIN_ROWS {
            for (i, &v) in vals.iter().enumerate() {
                if self.admit(valid, i, v) {
                    push_shifted(&mut self.s1, &mut self.s2, v, shift);
                }
            }
            return;
        }

        let mut b1: ExpBuckets = ExpBuckets::new();
        let mut b2: ExpBuckets = ExpBuckets::new();
        for (i, &v) in vals.iter().enumerate() {
            if self.admit(valid, i, v) {
                push_shifted_exp(&mut self.s1, &mut self.s2, &mut b1, &mut b2, v, shift);
            }
        }
        b1.drain_into(&mut self.s1);
        b2.drain_into(&mut self.s2);
    }

    /// The same loop, compiled with FMA so `two_prod`'s `mul_add` becomes an inline `vfmadd`
    /// instead of a call into libm's `fma`. Exact either way, so the results are bit-identical.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fold_slice_fma(&mut self, vals: &[f64], valid: Option<Validity<'_>>, shift: f64) {
        self.fold_slice_generic(vals, valid, shift)
    }

    /// Picks the fastest build of the loop this CPU can run. Detection is cached by std,
    /// so each call costs about one atomic load.
    #[inline]
    fn fold_slice(&mut self, vals: &[f64], valid: Option<Validity<'_>>, shift: f64) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both features were detected on this CPU just above.
            unsafe { self.fold_slice_fma(vals, valid, shift) };
            return;
        }
        self.fold_slice_generic(vals, valid, shift)
    }

    /// Absorbs another chunk's totals. Every piece merges exactly: counts add, min and max
    /// combine, and `FsumState::merge` never rounds.
    fn absorb(&mut self, other: &ColumnAcc) {
        self.n += other.n;
        self.missing += other.missing;
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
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
    fn fold(&mut self, s: &Series, shift: f64) -> PolarsResult<()> {
        if !s.dtype().is_primitive_numeric() {
            polars_bail!(
                InvalidOperation:
                "ttest_1samp expected a numeric column, got '{}' of dtype {}", s.name(), s.dtype()
            );
        }

        let ca: Float64Chunked = <f64 as BroadcastIn>::to_ca(s)?;
        let nulls: usize = ca.null_count();
        self.missing += nulls as u64;

        // `to_ca` rechunks, so there is one array. Its values form one contiguous slice
        // whether or not it holds nulls, and the validity bitmap marks the real slots. A short
        // column folds straight into `self`. A long one splits: rayon may schedule it any way
        // it likes, because an exact merge cannot be changed by the partition. The grain is
        // `fsum`'s, so a huge column queues a bounded number of accumulators.
        if ca.chunks().len() == 1 {
            let arr = ca.downcast_iter().next().expect("one chunk after rechunk");
            let vals: &[f64] = arr.values();
            let valid: Option<Validity<'_>> = if nulls == 0 {
                None
            } else {
                arr.validity().map(|bm| {
                    let (bytes, off, _len): (&[u8], usize, usize) = bm.as_slice();
                    Validity { bytes, off }
                })
            };

            let grain: usize = fsum_grain(vals.len());
            if vals.len() <= grain {
                self.fold_slice(vals, valid, shift);
                return Ok(());
            }
            let parts: Vec<ColumnAcc> = vals
                .par_chunks(grain)
                .enumerate()
                .map(|(c, chunk): (usize, &[f64])| {
                    let mut part: ColumnAcc = ColumnAcc::default();
                    part.fold_slice(chunk, valid.map(|m: Validity<'_>| m.at(c * grain)), shift);
                    part
                })
                .collect();
            for part in &parts {
                self.absorb(part);
            }
            return Ok(());
        }

        // Unreachable after `to_ca`'s rechunk. Kept so that an input with several chunks is
        // still folded in full rather than truncated.
        for v in ca.iter().flatten() {
            if v.is_nan() {
                self.missing += 1;
                continue;
            }
            self.n += 1;
            self.lo = self.lo.min(v);
            self.hi = self.hi.max(v);
            push_shifted(&mut self.s1, &mut self.s2, v, shift);
        }
        Ok(())
    }

    /// Closes the accumulator and rounds the two exact sums to a (hi, lo) pair.
    /// A sum that overflowed is an error here, not a silently infinite
    /// statistic later.
    fn finish(&self) -> PolarsResult<ColumnStats> {
        let to_polars = |e: PMFError| polars_err!(ComputeError: "{}", e);
        Ok(ColumnStats {
            n: self.n,
            s1: self.s1.finish_pair().map_err(to_polars)?,
            s2: self.s2.finish_pair().map_err(to_polars)?,
            missing: self.missing,
            // The finite guard keeps an all-infinity column on its documented NaN path.
            uniform: (self.n > 0 && self.lo == self.hi && self.lo.is_finite()).then_some(self.lo),
        })
    }
}

/// Fold-and-finish in one call, for a column that arrives whole. The eager path and the
/// expression plugins both enter the accumulator through here, so neither can drift from
/// the streamed path.
fn series_sums(s: &Series, shift: f64) -> PolarsResult<ColumnStats> {
    let mut acc: ColumnAcc = ColumnAcc::default();
    acc.fold(s, shift)?;
    acc.finish()
}

/// The outcome of one test. `ci_lower`/`ci_upper` are NaN when no confidence level was
/// asked for; the caller decides whether to surface the columns at all.
#[derive(Debug, Clone, Copy)]
pub struct TTestOutcome {
    pub statistic: f64,
    pub pvalue: f64,
    pub df: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

impl TTestOutcome {
    /// The "no answer" result. Returned whenever the test cannot be computed at all:
    /// missing data under `propagate`, fewer than two observations, or a sum poisoned by
    /// an infinity.
    fn nan() -> Self {
        Self { statistic: NAN, pvalue: NAN, df: NAN, ci_lower: NAN, ci_upper: NAN }
    }
}

/// Turns one column's aggregate into a test result: the t statistic, its p-value, the
/// degrees of freedom and - when asked for - the confidence interval.
///
/// This is the whole test. Everything above it only counts and adds up; nothing here
/// touches Python, Polars or threads, which is what makes it directly testable and what
/// lets the eager form and the expression form share one definition of the answer.
///
/// `df` is NaN when the policy is `propagate` and something was missing, but it is still
/// `n - 1` when the data merely contained an infinity.
pub fn ttest_from_stats(
    stats: &ColumnStats,
    popmean: f64,
    confidence_level: Option<f64>,
    alternative: Alternative,
    nan_policy: NanPolicy,
) -> PMFResult<TTestOutcome> {
    // Input(s)
    if !(popmean.is_finite()) {
        return Err(PMFError::value("Parameter 'popmean' must be a finite value."));
    }

    if let Some(level) = confidence_level {
        if level < 0.0 || level > 1.0 || !(level.is_finite()) {
            return Err(PMFError::value(
                "Parameter 'confidence_level' must be within the interval [0; 1]."
            ));
        }
    }

    match nan_policy {
        NanPolicy::Raise if stats.missing > 0 => {
            return Err(PMFError::value(format!(
                "The input contains {} null or nan value(s) and 'nan_policy' is 'raise'.",
                stats.missing
            )));
        }
        // Reports `df` as NaN here too, not `n - 1`.
        NanPolicy::Propagate if stats.missing > 0 => return Ok(TTestOutcome::nan()),
        _ => {}
    }

    // Engine
    // Fewer than two kept observations leaves no sample variance to divide by.
    if stats.n < 2 {
        let mut out: TTestOutcome = TTestOutcome::nan();
        if stats.n == 1 {
            out.df = 0.0;
        }
        return Ok(out);
    }

    let n:  f64 = stats.n as f64;
    let df: f64 = n - 1.0;

    // The whole point of shifting by `popmean`: the numerator is a division, never a
    // subtraction of two large nearly-equal numbers.
    let diff: f64 = stats.s1.0 / n + stats.s1.1 / n;

    // M2 = Σd² − (Σd)²/n. Both totals are exact pairs of error-free-transformed inputs, so
    // taking the difference in double-double resolves the cancellation to ~eps·(1 + eps·t²/df):
    // full precision until |t| nears 1e8 (in f64 the error was eps·(1 + t²/df)).
    // The quotient is taken before the product so the correction only overflows where the
    // true value does. Non-finite totals keep the plain f64 spelling and its NaN/inf
    // semantics. `raw < 0.0` is false for NaN, so clamping does not turn an
    // infinity-poisoned sum into a spurious zero variance.
    let raw: f64 = if stats.s1.0.is_finite() && stats.s2.0.is_finite() {
        let corr: (f64, f64) = dd_mul(dd_div(stats.s1, (n, 0.0)), stats.s1);
        if corr.0.is_finite() {
            let r: (f64, f64) = dd_sub(stats.s2, corr);
            r.0 + r.1
        } else {
            stats.s2.0 - corr.0
        }
    } else {
        stats.s2.0 - stats.s1.0 * stats.s1.0 / n
    };
    // Trust the min/max only while the shift itself stayed finite: if v − popmean
    // overflowed, the statistic is NaN and the interval has to follow it.
    let uniform: Option<f64> = stats.uniform.filter(|_| diff.is_finite());
    let m2: f64 = if uniform.is_some() || raw < 0.0 { 0.0 } else { raw };

    // A constant sample's mean is that value exactly; popmean + Σd/n can be an ulp off it.
    let mean: f64 = uniform.unwrap_or(popmean + diff);
    let sem:  f64 = (m2 / df / n).sqrt();

    // `sem` is non-finite when the data held an infinity, which makes the variance NaN.
    // `sem` is exactly zero when every observation was identical: the test degenerates
    // to "is the mean the popmean", which is +/-inf if it is not and NaN if it is.
    let statistic: f64 = if !(sem.is_finite()) || !(diff.is_finite()) {
        NAN
    } else if sem > 0.0 {
        diff / sem
    } else if diff == 0.0 {
        NAN
    } else if diff > 0.0 {
        INFINITY
    } else {
        NEG_INFINITY
    };

    // `sf` and `cdf` reject a non-finite `x`, so an infinite statistic is answered from
    // the limit instead of being handed over.
    let pvalue: f64 = if statistic.is_nan() {
        NAN
    } else if statistic.is_infinite() {
        match alternative {
            Alternative::TwoSided => 0.0
            ,Alternative::Greater => if statistic > 0.0 { 0.0 } else { 1.0 }
            ,Alternative::Less    => if statistic > 0.0 { 1.0 } else { 0.0 },
        }
    } else {
        match alternative {
            // 2*S(|t|) is exactly 2*upper_tail(t), the accurate two-tailed form, for
            // every t including 0 - where `sf` returns 1/2 and the product is 1.
            Alternative::TwoSided => 2.0 * sf(statistic.abs(), df, 0.0, 1.0)?
            ,Alternative::Greater => sf(statistic, df, 0.0, 1.0)?
            ,Alternative::Less    => cdf(statistic, df, 0.0, 1.0)?,
        }
    };

    // Bounds are the standard t quantile scaled by `sem` about `mean`, the same recipe
    // `crate::stats::t::interval` uses. `ppf`/`isf` reject scale <= 0 or NaN, so the
    // degenerate spreads are answered directly: a zero spread collapses the interval
    // onto the mean.
    let (ci_lower, ci_upper): (f64, f64) = match confidence_level {
        None => (NAN, NAN),
        Some(_) if !(sem.is_finite()) => (NAN, NAN),
        Some(_) if sem == 0.0 => match alternative {
            Alternative::TwoSided => (mean, mean)
            ,Alternative::Greater => (mean, INFINITY)
            ,Alternative::Less    => (NEG_INFINITY, mean),
        },
        Some(level) => match alternative {
            Alternative::TwoSided => {
                // For q < 1/2, ppf(q) and isf(q) invert the same standard quantile and
                // differ only in the sign of the scale, so it is inverted once. At q = 1/2
                // (level 0) both return `mean` itself; the zero branch reproduces that
                // exactly, signed zero included.
                let x: f64 = isf((1.0 - level) / 2.0, df, 0.0, 1.0)?;
                if x == 0.0 {
                    (mean, mean)
                } else {
                    (x.mul_add(-sem, mean), x.mul_add(sem, mean))
                }
            }
            // isf(level) == ppf(1 − level): identical for level >= 0.5, where the
            // complement is exact; for tiny levels 1 − level rounds to 1 and ppf would
            // return +inf.
            Alternative::Greater => (isf(level, df, mean, sem)?, INFINITY),
            Alternative::Less    => (NEG_INFINITY, ppf(level, df, mean, sem)?),
        },
    };

    let result: TTestOutcome = TTestOutcome { statistic, pvalue, df, ci_lower, ci_upper };

    // Output(s)
    return Ok(result);
}

/// The sample, resolved to something that can be reduced once `popmean` is known.
///
/// Two phases are needed now that the shift is `popmean`: the column count has to be read
/// first so the parameter can broadcast, and only then can the data be folded.
enum Sample {
    /// A list, an iterable or a `pl.Series` - already one materialised column.
    Column(Series),

    /// A `pl.DataFrame` - k columns already in memory, folded one per thread.
    Frame(DataFrame),

    /// Still unevaluated. Held unbound so `Sample` needs no lifetime parameter.
    Lazy(Py<PyAny>),
}

/// Works out which of the accepted inputs `a` actually is, and returns the column names
/// together with a handle the second phase can fold.
///
/// Phase one: the column names, and a handle to fold later. Takes no `Python` token -
/// every operation here goes through `a`, which already carries one.
fn sample_from(a: &Bound<'_, PyAny>) -> PyResult<(Vec<PlSmallStr>, Sample)> {
    let frame_names = |df: &DataFrame| -> Vec<PlSmallStr> {
        df.columns().iter().map(|c: &Column| c.as_materialized_series().name().clone()).collect()
    };

    // The probe order is `misc::fsum`'s: a bare list must not pay for two failed frame
    // probes, each of which raises and discards an `AttributeError`.
    if let Ok(list) = a.cast::<PyList>() {
        let s: Series = iter_to_series(list.iter().map(Ok))?;
        return Ok((vec![PlSmallStr::from_static("a")], Sample::Column(s)));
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
                    "ttest_1samp expected a numeric column, got '{}' of dtype {}",
                    s.name(), s.dtype()
                )).into());
            }
        }
        return Ok((frame_names(&head), Sample::Lazy(a.clone().unbind())));
    }

    let s: Series = iter_to_series(PyIterator::from_object(a)?)?;
    Ok((vec![PlSmallStr::from_static("a")], Sample::Column(s)))
}

/// Phase two: fold, one shift per column. Sends each `Sample` variant down its own route -
/// a single column straight through, a frame column-per-thread, a LazyFrame batch by
/// batch - and releases the GIL for all three.
fn reduce(py: Python<'_>, sample: &Sample, shifts: &[f64]) -> PyResult<Vec<ColumnStats>> {
    match sample {
        Sample::Column(s) => Ok(vec![
            py.detach(|| in_pool(|| series_sums(s, shifts[0]))).map_err(polars_value_err)?
        ]),
        Sample::Frame(df) => py
            .detach(|| -> PolarsResult<Vec<ColumnStats>> {
                in_pool(|| {
                    df.columns()
                        .par_iter()
                        .zip(shifts.par_iter())
                        .map(|(c, &shift)| series_sums(c.as_materialized_series(), shift))
                        .collect()
                })
            })
            .map_err(polars_value_err),
        Sample::Lazy(obj) => lazy_reduce(py, obj.bind(py), shifts),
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
) -> PyResult<Vec<ColumnStats>> {
    let mut accs: Vec<ColumnAcc> = vec![ColumnAcc::default(); shifts.len()];

    let fold_frame = |accs: &mut Vec<ColumnAcc>, df: DataFrame| -> PyResult<()> {
        py.detach(|| -> PolarsResult<()> {
            in_pool(|| {
                accs.par_iter_mut()
                    .zip(df.columns().par_iter())
                    .zip(shifts.par_iter())
                    .try_for_each(|((acc, c), &shift)| {
                        acc.fold(c.as_materialized_series(), shift)
                    })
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
        return Err(PMFError::runtime(
            "ttest_1samp needs LazyFrame.collect_batches to reduce a query without \
             materialising it; this polars build does not provide it."
        ).into());
    }

    accs.iter().map(|a| a.finish().map_err(polars_value_err)).collect()
}

/// Builds a one-column Series out of a Python iterable, so that a list reduces through
/// exactly the same kernel a `pl.Series` does and the two cannot disagree.
fn iter_to_series<'py>(
    items: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
) -> PyResult<Series> {
    let mut vals: Vec<Option<f64>> = Vec::new();
    for item in items {
        let obj: Bound<'_, PyAny> = item?;
        // `None` is a missing observation, exactly like a Polars null.
        vals.push(if obj.is_none() { None } else { Some(obj.extract::<f64>()?) });
    }
    Ok(Float64Chunked::from_iter_options(PlSmallStr::from_static("a"), vals.into_iter())
        .into_series())
}

/// Flattens a `pl.Series` parameter into values, a null becoming NaN so that the finite
/// check in `ttest_from_stats` is the single place a bad parameter is reported.
fn series_param(s: &Series) -> PolarsResult<Vec<f64>> {
    if !s.dtype().is_primitive_numeric() {
        polars_bail!(
            InvalidOperation:
            "ttest_1samp expected a numeric parameter, got dtype {}", s.dtype()
        );
    }
    let ca: Float64Chunked = <f64 as BroadcastIn>::to_ca(s)?;
    Ok(ca.iter().map(|v: Option<f64>| v.unwrap_or(NAN)).collect())
}

/// Flattens a frame parameter column by column, so that a 1xk frame and a kx1 frame both
/// read as the k values they look like.
fn frame_param(df: &DataFrame) -> PolarsResult<Vec<f64>> {
    let mut out: Vec<f64> = Vec::with_capacity(df.height() * df.width());
    for c in df.columns() {
        out.extend(series_param(c.as_materialized_series())?);
    }
    Ok(out)
}

/// Reads `popmean` or `confidence_level` in any of the shapes they are allowed to take.
///
/// A LazyFrame parameter *is* collected, but only as much of it as could be valid: only
/// 1 or `k` values can broadcast, so its width is checked against the schema first and its
/// rows are capped at what that width allows, plus one. A wrong argument (the sample
/// itself passed as `popmean`, say) is rejected after at most about `2k` values, not read
/// whole. It runs on the streaming engine, so a parameter computed from a large scan is
/// not built in memory either.
fn param_values(
    name: &str,
    obj: &Bound<'_, PyAny>,
    k: usize,
) -> PyResult<Vec<f64>> {
    // Scalar first, so the common case never pays for a failed frame probe.
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(vec![v]);
    }

    if let Ok(list) = obj.cast::<PyList>() {
        return list.iter().map(|item| item.extract::<f64>()).collect();
    }

    if let Ok(s) = obj.extract::<PySeries>() {
        return series_param(&s.0).map_err(polars_value_err);
    }

    if let Ok(df) = obj.extract::<PyDataFrame>() {
        return frame_param(&df.0).map_err(polars_value_err);
    }

    if obj.hasattr("_ldf")? {
        // A frame parameter is read as rows x columns values, and only 1 or `k` of them
        // broadcast - at least one even when `a` has no columns. The width comes from the
        // schema, which reads no data, and bounds the rows in turn; the extra row tells a
        // too-long argument apart without reading the rest of it.
        let cap: usize = k.max(1);
        let width: usize = obj.call_method0("collect_schema")?.len()?;
        if width > cap {
            return Err(PMFError::value(format!(
                "cannot broadcast '{name}' of {width} column(s) against {k} column(s)"
            )).into());
        }
        let max_rows: usize = cap / width.max(1);
        let kwargs: Bound<'_, PyDict> = PyDict::new(obj.py());
        kwargs.set_item("engine", "streaming")?;
        let df: DataFrame = obj
            .call_method1("limit", (max_rows + 1,))?
            .call_method("collect", (), Some(&kwargs))?
            .extract::<PyDataFrame>()?
            .0;
        if df.height() > max_rows {
            return Err(PMFError::value(format!(
                "cannot broadcast '{name}' of more than {max_rows} row(s) of {width} \
                 column(s) against {k} column(s)"
            )).into());
        }
        return frame_param(&df).map_err(polars_value_err);
    }

    Err(PMFError::value(format!(
        "Parameter '{name}' must be a float, list, pl.Series, pl.DataFrame or pl.LazyFrame."
    )).into())
}

/// NumPy's and polars' broadcasting rule, over columns rather than rows: one value covers
/// every column, otherwise there must be exactly one per column.
fn broadcast_param(name: &str, vals: Vec<f64>, k: usize) -> PyResult<Vec<f64>> {
    match vals.len() {
        1 => Ok(vec![vals[0]; k]),
        n if n == k => Ok(vals),
        n => Err(PMFError::value(format!(
            "cannot broadcast '{name}' of length {n} against {k} column(s)"
        )).into()),
    }
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # One-Sample T-Test [ttest_1samp]
/// Tests the null hypothesis that the mean of a sample equals a given population mean.
///
/// The one-sample t-test asks how far the sample mean sits from a hypothesized value,
/// measured in standard errors. Under the null hypothesis — that the sample was drawn
/// from a population whose mean really is `popmean` — that distance follows Student's
/// t-distribution with `n - 1` degrees of freedom, so a large statistic means the data
/// would have been surprising had the null been true.
///
/// The hypotheses are H₀: μ = μ₀ against H₁: μ ≠ μ₀ (`'two-sided'`), H₁: μ < μ₀
/// (`'less'`) or H₁: μ > μ₀ (`'greater'`), where μ is the mean of the population the
/// sample came from and μ₀ is `popmean`. Only the mean is under test: nothing reported
/// here is a statement about the median, the variance or the shape of the distribution.
///
/// The statistic is *exactly* t-distributed — and the p-value and the interval therefore
/// exact rather than approximate — only when the following hold:
///
/// * **Independence** — Observations do not inform one another, which in practice means a
///   random sample from the population. Repeated measures on one subject, an
///   autocorrelated time series and clustered sampling all break this, and more data
///   does not repair it: it only sharpens a wrong answer.
/// * **Normality** — The population is normally distributed. This is the assumption the
///   Central Limit Theorem relaxes: for a large `n` (as a rule of thumb, n ≥ 30), the sample mean is
///   approximately normal whatever the population looks like, so the test stays
///   approximately valid. Small samples are where the assumption has to hold literally.
/// * **Identical distribution** — Every observation comes from the same population, so a
///   single μ and a single σ describe all of them.
/// * **Continuous, interval-scale measurement** — The outcome variable must be measured
///   on a scale where the distance between values is meaningful (interval or ratio scale).
///   The test is not valid for ordinal ratings or categorical variables.
/// * **No extreme outliers** — The mean and the sample standard deviation are both
///   non-robust. One extreme value shifts the numerator and inflates the denominator at
///   the same time, which usually costs power, but it does so invisibly.
/// * **`popmean` fixed in advance** — μ₀ is a hypothesis about the population, not a
///   number read off the sample. Choosing it after seeing the data invalidates the
///   p-value.
///
/// ## Mathematical Definition
/// For a sample `x₁, ..., xₙ` and a hypothesized mean `μ₀`, write the sample mean, the
/// sample variance and the standard error of the mean as:
///
/// ![ttest_1samp — sample mean, variance and standard error](https://latex.codecogs.com/svg.image?%5Cbar%7Bx%7D=%5Cfrac%7B1%7D%7Bn%7D%5Csum_%7Bi=1%7D%5E%7Bn%7Dx_i,%5Cquad%20s%5E2=%5Cfrac%7B1%7D%7Bn-1%7D%5Csum_%7Bi=1%7D%5E%7Bn%7D%5Cleft%28x_i-%5Cbar%7Bx%7D%5Cright%29%5E2,%5Cquad%20%5Cmathrm%7BSE%7D=%5Cfrac%7Bs%7D%7B%5Csqrt%7Bn%7D%7D)
///
/// The statistic and the degrees of freedom reported as `df` are then:
///
/// ![ttest_1samp — statistic and degrees of freedom](https://latex.codecogs.com/svg.image?t=%5Cfrac%7B%5Cbar%7Bx%7D-%5Cmu_0%7D%7Bs/%5Csqrt%7Bn%7D%7D,%5Cquad%20%5Cnu=df=n-1)
///
/// Writing `Fν` for the CDF of Student's t-distribution with ν degrees of freedom, the
/// p-value is read from whichever tail `alternative` names:
///
/// ![ttest_1samp — p-value by alternative](https://latex.codecogs.com/svg.image?p=%5Cbegin%7Bcases%7D2%5Cleft%5B1-F_%7B%5Cnu%7D%5Cleft%28%5Cleft%7Ct%5Cright%7C%5Cright%29%5Cright%5D%26%5Ctext%7Btwo-sided%7D%5C%5C1-F_%7B%5Cnu%7D%5Cleft%28t%5Cright%29%26%5Ctext%7Bgreater%7D%5C%5CF_%7B%5Cnu%7D%5Cleft%28t%5Cright%29%26%5Ctext%7Bless%7D%5Cend%7Bcases%7D)
///
/// The two-sided form is twice one upper tail, not the difference of two tails: at large
/// `|t|` the difference cancels to nothing while the product stays accurate.
///
/// Writing `t_{q,ν}` for the quantile `Fν⁻¹(q)` and `C` for `confidence_level`, the
/// bounds reported as `ci_lower` and `ci_upper` are:
///
/// ![ttest_1samp — confidence bounds by alternative](https://latex.codecogs.com/svg.image?%5Ctext%7BCI%7D=%5Cbegin%7Bcases%7D%5Cleft%28%5Cbar%7Bx%7D-t_%7B%5Cfrac%7B1&plus;C%7D%7B2%7D,%5Cnu%7D%5Ccdot%5Cmathrm%7BSE%7D,%5C%3B%5Cbar%7Bx%7D&plus;t_%7B%5Cfrac%7B1&plus;C%7D%7B2%7D,%5Cnu%7D%5Ccdot%5Cmathrm%7BSE%7D%5Cright%29%26%5Ctext%7Btwo-sided%7D%5C%5C%5Cleft%28%5Cbar%7Bx%7D-t_%7BC,%5Cnu%7D%5Ccdot%5Cmathrm%7BSE%7D,%5C%3B&plus;%5Cinfty%5Cright%29%26%5Ctext%7Bgreater%7D%5C%5C%5Cleft%28-%5Cinfty,%5C%3B%5Cbar%7Bx%7D&plus;t_%7BC,%5Cnu%7D%5Ccdot%5Cmathrm%7BSE%7D%5Cright%29%26%5Ctext%7Bless%7D%5Cend%7Bcases%7D)
///
/// The interval is centred on the sample mean `x̄`, never on `μ₀`: it estimates the
/// population mean rather than describing the null. The two agree, so an interval at
/// level `C` contains `μ₀` exactly when the p-value for the same `alternative` exceeds
/// `1 − C`.
///
/// ## Arguments
/// * `a` — The sample. A Python list, a `pl.Series`, a `pl.DataFrame` or a
///   `pl.LazyFrame`; a frame is tested one column at a time. A LazyFrame is consumed in
///   streaming batches and folded as each one arrives, so this function never
///   materialises it in full (see the Polars section for what the query itself may hold).
/// * `popmean` — The hypothesized population mean `μ₀`. A float, list, `pl.Series`,
///   `pl.DataFrame` or `pl.LazyFrame`. One value covers every column of `a`; otherwise
///   there must be exactly one per column.
/// * `confidence_level` — Confidence level `C` for the interval, within `[0; 1]`.
///   Broadcasts like `popmean`. `None` omits the interval columns entirely
///   (default: None).
/// * `alternative` — Which tail the alternative hypothesis occupies: `'two-sided'`,
///   `'less'` or `'greater'` (default: 'two-sided').
/// * `nan_policy` — What to do with a missing observation: `'propagate'`, `'omit'`
///    or `'raise'` (default: 'propagate').
///
/// ## Returns
/// A `pl.DataFrame` with one row per tested column and the columns `column`, `statistic`,
/// `pvalue` and `df`, plus `ci_lower` and `ci_upper` when `confidence_level` is given.
/// Every numeric column is `Float64`, and a degenerate test reports `NaN` rather than a null.
///
/// ## Notes
/// * A Polars `null` and a float `NaN` are both missing observations here, and
///   `nan_policy` governs both.
/// * A one-sided alternative gives a one-sided interval: `'greater'` returns
///   `(lower, inf)` and `'less'` returns `(-inf, upper)`.
/// * The two sums are taken about `popmean` and accumulated exactly, so the reported
///   statistic does not depend on how many threads ran or how the scan was split.
/// 
/// A test can degenerate, and each way degenerates differently:
///
/// * **Nothing to test** — With no kept observation, every output is `NaN`, `df` included.
///   With exactly one, `df` is `0` while `statistic`, `pvalue` and both bounds are
///   `NaN` (i.e., one observation leaves no sample variance to divide by).
/// * **No spread** — When every kept observation is identical, the standard error is zero
///   and the test degenerates to "is `x̄` equal to `μ₀`". `statistic` is `+inf` when
///   `x̄ > μ₀` and `-inf` when `x̄ < μ₀`, with the p-value at its limit of `0` or `1`;
///   when `x̄ = μ₀` exactly, it is `NaN`, because `0/0` names no answer. The interval
///   collapses onto `x̄`, or onto the half-line bounded by it.
/// * **An infinity in the data** — The variance is undefined, so `statistic`, `pvalue`
///   and both bounds are `NaN` — but `df` is still `n - 1`, since the count survives
///   what the arithmetic does not.
/// * **`propagate` meeting a missing value** — Every output is `NaN`, `df` included: no
///   count is reported for a sample that was not tested.
///
/// A caller's mistake is not a degenerate test and is not reported as `NaN`. A
/// non-finite `popmean`, a `confidence_level` outside `[0; 1]`, `nan_policy = 'raise'`
/// meeting a missing value, or a sum of finite values that overflows `f64` all raise
/// rather than returning a frame. The expression form differs on one point: a bad
/// `popmean` or `confidence_level` reports `NaN` for that group, and only
/// `nan_policy = 'raise'` fails the query.
/// 
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab import stats as rl
///
/// >>> a = [5.1, 4.9, 6.2, 5.7, 5.5, 5.0, 6.1, 5.8]
/// >>> res = rl.ttest_1samp(a, 5.0)
/// >>> res["statistic"][0]
/// 3.050379759742786
/// >>> res["pvalue"][0]
/// 0.01857328017094349
/// >>> res["df"][0]
/// 7.0
///
/// >>> res = rl.ttest_1samp(a, 5.0, confidence_level = 0.95)
/// >>> (res["ci_lower"][0], res["ci_upper"][0])
/// (5.120835310571857, 5.954164689428143)
///
/// >>> rl.ttest_1samp(a, 5.0, alternative = "greater")["pvalue"][0]
/// 0.009286640085471745
///
/// >>> rl.ttest_1samp(a, 5.0, alternative = "less", confidence_level = 0.95)["ci_upper"][0]
/// 5.8713390890456685
/// 
/// >>> b = [5.1, 4.9, float("nan"), 5.7, 6.0]
/// >>> rl.ttest_1samp(b, 5.0)["statistic"][0]
/// nan
/// >>> rl.ttest_1samp(b, 5.0, nan_policy = "omit")["statistic"][0]
/// 1.6590301240125065
/// 
/// >>> lf = pl.LazyFrame({"height": a, "weight": [x * 2.0 for x in a]})
/// >>> res = rl.ttest_1samp(lf, [5.0, 11.0])
/// >>> res["column"].to_list()
/// ['height', 'weight']
/// >>> res["statistic"].to_list()
/// [3.050379759742786, 0.21281719254019424]
/// ```
/// 
/// ## Polars
/// A frame is tested one column at a time, and `popmean` broadcasts across those columns:
///
/// ```python
/// >>> lf = pl.LazyFrame({"height": a, "weight": [x * 2.0 for x in a]})
/// >>> res = rl.ttest_1samp(lf, [5.0, 11.0])
/// >>> res["column"].to_list()
/// ['height', 'weight']
/// >>> res["statistic"].to_list()
/// [3.050379759742786, 0.21281719254019424]
/// ```
///
/// The expression form returns a struct column, so it can be unnested or read field by field, and it is called once per group:
///
/// ```python
/// >>> from rustylab import expr
/// >>> df = pl.DataFrame({"g": ["x"] * 5 + ["y"] * 5,
/// ...                    "v": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 11.0, 13.0, 14.0]})
/// >>> (df.group_by("g")
/// ...    .agg(expr.stats.ttest_1samp("v", 3.0).alias("r"))
/// ...    .sort("g")
/// ...    .unnest("r"))
/// ```
///
/// A `pl.LazyFrame` is never materialised by this function: the query is pulled back one
/// streaming batch at a time and each batch folded into per-column accumulators, so peak
/// memory is one batch of about a million values (at least 1,024 rows, so more for a
/// frame over 1,024 columns wide), not one column. That holds as long as
/// the query itself streams: a `sort`, a `group_by`, or a `map_batches` not marked
/// `is_elementwise=True` in `a` must see all of its input before emitting a row, and
/// Polars holds that in memory whatever happens downstream. Row order does not change
/// the result, so a `sort` in `a` only costs memory and can be dropped.
/// 
/// ## Expression
/// Returns a struct column with the fields `statistic`, `pvalue`, `df`, `ci_lower` and
/// `ci_upper`. The two interval fields are `NaN` unless `confidence_level` is given.
///
/// `popmean` and `confidence_level` are read once per group, from the first row, so
/// within a group they must be a literal or a constant column. A Polars `null` and a
/// float `NaN` are both missing observations, and `nan_policy` governs both;
/// `nan_policy="raise"` fails the query rather than nulling the result.
///
/// Like every plugin reduction, this one is handed the column already materialised:
/// Polars buffers the group before calling it, under the in-memory and the streaming
/// engine alike. It runs the test once per group and returns the five fields together.
/// Both costs are bounded by one group, which is what this form is for.
///
/// For a single large column prefer the eager `rustylab.stats.ttest_1samp` and pass it
/// the LazyFrame: it folds the column one streamed batch at a time, in a single pass,
/// and never holds it whole.
///
/// ## References
/// * [Student's t-test](https://en.wikipedia.org/wiki/Student%27s_t-test)
/// * [Student (1908) — The Probable Error of a Mean](https://doi.org/10.2307/2331554)
/// * [Confidence Interval](https://en.wikipedia.org/wiki/Confidence_interval)
#[pyfunction(name = "ttest_1samp")]
#[pyo3(signature = (
    a,
    popmean,
    confidence_level = None,
    alternative = "two-sided",
    nan_policy = "propagate"
))]
#[pyo3(text_signature = "(a, popmean, confidence_level=None, alternative='two-sided', nan_policy='propagate')")]
pub fn ttest_1samp_py(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    popmean: &Bound<'_, PyAny>,
    confidence_level: Option<&Bound<'_, PyAny>>,
    alternative: &str,
    nan_policy: &str,
) -> PyResult<PyDataFrame> {
    let alt: Alternative = Alternative::from_name(alternative)?;
    let pol: NanPolicy = NanPolicy::from_name(nan_policy)?;

    let (names, sample): (Vec<PlSmallStr>, Sample) = sample_from(a)?;
    let k: usize = names.len();

    let popmeans: Vec<f64> =
        broadcast_param("popmean", param_values("popmean", popmean, k)?, k)?;

    // Checked here as well as in `ttest_from_stats`: `popmean` is the shift now, so a
    // non-finite one would poison every sum before that check was ever reached.
    for pm in &popmeans {
        if !pm.is_finite() {
            return Err(PMFError::value("Parameter 'popmean' must be a finite value.").into());
        }
    }

    let levels: Option<Vec<f64>> = match confidence_level {
        None => None,
        Some(obj) => Some(broadcast_param(
            "confidence_level",
            param_values("confidence_level", obj, k)?,
            k,
        )?),
    };

    let stats: Vec<ColumnStats> = reduce(py, &sample, &popmeans)?;

    // A parameter error - a non-finite popmean, a confidence level outside [0; 1], or a
    // `raise` policy meeting missing data - is the caller's mistake, not one column's bad
    // luck, so it fails the whole frame rather than reporting NaN for one column.
    let mut statistic: Vec<f64> = Vec::with_capacity(k);
    let mut pvalue: Vec<f64> = Vec::with_capacity(k);
    let mut dfs: Vec<f64> = Vec::with_capacity(k);
    let mut ci_lower: Vec<f64> = Vec::with_capacity(k);
    let mut ci_upper: Vec<f64> = Vec::with_capacity(k);

    for (i, cs) in stats.iter().enumerate() {
        let level: Option<f64> = levels.as_ref().map(|v: &Vec<f64>| v[i]);
        let out: TTestOutcome = ttest_from_stats(cs, popmeans[i], level, alt, pol)?;
        statistic.push(out.statistic);
        pvalue.push(out.pvalue);
        dfs.push(out.df);
        ci_lower.push(out.ci_lower);
        ci_upper.push(out.ci_upper);
    }

    let mut cols: Vec<Column> = Vec::with_capacity(6);
    cols.push(
        StringChunked::from_iter_values(
            PlSmallStr::from_static("column"),
            names.iter().map(|n: &PlSmallStr| n.as_str()),
        )
        .into_column(),
    );
    cols.push(Float64Chunked::from_vec(PlSmallStr::from_static("statistic"), statistic).into_column());
    cols.push(Float64Chunked::from_vec(PlSmallStr::from_static("pvalue"), pvalue).into_column());
    cols.push(Float64Chunked::from_vec(PlSmallStr::from_static("df"), dfs).into_column());
    if levels.is_some() {
        cols.push(Float64Chunked::from_vec(PlSmallStr::from_static("ci_lower"), ci_lower).into_column());
        cols.push(Float64Chunked::from_vec(PlSmallStr::from_static("ci_upper"), ci_upper).into_column());
    }

    let out: DataFrame = DataFrame::new(k, cols).map_err(polars_value_err)?;

    Ok(PyDataFrame(out))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGINS
//-----------------------------------------------------------------------------#
/// The two string parameters the Python wrapper serialises into every plugin call.
/// `popmean` and `confidence_level` travel as input columns instead, so they can be
/// expressions rather than constants baked into the plan.
#[derive(Deserialize)]
struct TTestKwargs {
    alternative: String,
    nan_policy: String,
}

/// The single scalar an expression parameter carries.
/// A literal arrives as a length-1 column and a real column is read at row 0: a test has
/// one `popmean` per group, never one per row. A null reads as "absent", which is what
/// distinguishes "no confidence level" from "a confidence level of NaN".
fn expr_param(s: &Series, name: &str) -> PolarsResult<Option<f64>> {
    if s.is_empty() {
        polars_bail!(ComputeError: "'{}' must supply one value, got an empty column", name);
    }
    if s.dtype().is_null() {
        return Ok(None);
    }
    if !s.dtype().is_primitive_numeric() {
        polars_bail!(ComputeError: "'{}' must be numeric, got dtype {}", name, s.dtype());
    }
    let ca: Float64Chunked = <f64 as BroadcastIn>::to_ca(s)?;
    Ok(ca.get(0))
}

/// A one-row Float64 column. NaN, not null: the eager frame reports a degenerate test as
/// NaN and the two forms have to agree.
fn expr_cell(name: &str, v: f64) -> Series {
    Float64Chunked::from_vec(PlSmallStr::from(name), vec![v]).into_series()
}

/// Runs the test once for one plugin call: reads the two parameters off row 0, folds the
/// data column, and hands the aggregate to `ttest_from_stats`.
///
/// The struct plugin below goes through here, once per group.
fn ttest_1samp_expr_outcome(
    inputs: &[Series],
    kwargs: &TTestKwargs,
) -> PolarsResult<TTestOutcome> {
    let alt: Alternative = Alternative::from_name(&kwargs.alternative)
        .map_err(|e: PMFError| polars_err!(ComputeError: "{}", e))?;
    let pol: NanPolicy = NanPolicy::from_name(&kwargs.nan_policy)
        .map_err(|e: PMFError| polars_err!(ComputeError: "{}", e))?;

    let popmean: f64 = expr_param(&inputs[1], "popmean")?.unwrap_or(NAN);
    let level: Option<f64> = expr_param(&inputs[2], "confidence_level")?;

    // A bad parameter reports NaN for the cell, and a non-finite shift cannot be folded
    // with in any case.
    if !popmean.is_finite() {
        return Ok(TTestOutcome::nan());
    }

    let stats: ColumnStats = in_pool(|| series_sums(&inputs[0], popmean))?;

    // The one place this module departs from "a bad parameter reports NaN": `raise` is
    // an explicit request to fail, so it fails the query.
    if pol == NanPolicy::Raise && stats.missing > 0 {
        polars_bail!(
            ComputeError:
            "the input contains {} null or nan value(s) and 'nan_policy' is 'raise'",
            stats.missing
        );
    }

    Ok(ttest_from_stats(&stats, popmean, level, alt, pol).unwrap_or_else(|_| TTestOutcome::nan()))
}

/// The fields of the expression's struct, in output order.
const TTEST_FIELDS: [&str; 5] = ["statistic", "pvalue", "df", "ci_lower", "ci_upper"];

/// The output schema: a struct of five Float64 fields. Polars names the column after the
/// first input whatever is set here; the Python wrapper renames it.
fn ttest_1samp_output(input_fields: &[Field]) -> PolarsResult<Field> {
    let fields: Vec<Field> = TTEST_FIELDS.iter()
        .map(|n| Field::new(PlSmallStr::from_static(n), DataType::Float64))
        .collect();
    Ok(Field::new(input_fields[0].name().clone(), DataType::Struct(fields)))
}

/// The whole test as a one-row struct: one fold of the column per group.
#[polars_expr(output_type_func = ttest_1samp_output)]
fn stats_ttest_1samp_expr(inputs: &[Series], kwargs: TTestKwargs) -> PolarsResult<Series> {
    let out: TTestOutcome = ttest_1samp_expr_outcome(inputs, &kwargs)?;
    let vals = [out.statistic, out.pvalue, out.df, out.ci_lower, out.ci_upper];
    let cols: Vec<Series> = TTEST_FIELDS.iter().zip(vals).map(|(n, v)| expr_cell(n, v)).collect();
    Ok(StructChunked::from_series(inputs[0].name().clone(), 1, cols.iter())?.into_series())
}
