//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyList, PyIterator, PyDict, PyFloat};
use pyo3_polars::{PySeries, PyDataFrame};
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use rayon::prelude::*;
use crate::constants::{FSUM_BATCH_MIN_ROWS, FSUM_BATCH_VALUES, FSUM_BUCKET_MIN_ROWS};
use crate::stats::descriptive::moments::expr_work;
use crate::utils::{
    number_pair, one_row_frame, polars_value_err, ArrowFrames, BroadcastIn, in_pool, ldexp, two_sum,
    Validity,
};

//-----------------------------------------------------------------------------#
// ---- FSUM FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// Grain for a parallel split over a contiguous slice, namely to chunk it into per-chunk
/// accumulators.
///
/// A function of `len` alone - never of `rayon::current_num_threads()`. The value of a
/// sum does not depend on how the input is split, but whether an intermediate overflows
/// does, so a machine-dependent split would make `OverflowError` machine-dependent too:
/// a column near `f64::MAX` would raise on a 16-core box and return a finite value on an
/// 8-core one. Rayon still adapts the *scheduling*; it does not need to adapt the split.
///
/// `MIN_GRAIN` only has to cover rayon's split cost - ~0.5 us against the ~100-350 us a
/// 16 384-row chunk takes (roughly 6-22 ns/element, depending on the kernel) - which is why
/// the exact figure stops mattering once it is clear of it.
/// `MAX_CHUNKS` caps the task count so a ten-billion-row column does not queue millions
/// of accumulators.
#[inline]
pub fn fsum_grain(len: usize) -> usize {
    const MIN_GRAIN:  usize = 1 << 14;   // 16 384
    const MAX_CHUNKS: usize = 1024;

    core::cmp::max(MIN_GRAIN, len.div_ceil(MAX_CHUNKS))
}

/// The running state of an exact summation: a set of non-overlapping partials whose
/// sum is, at every point, the exact total of everything fed in so far.
///
/// Split out of `fsum` so the same pass can be resumed across chunks. That is what lets
/// a LazyFrame be reduced one morsel at a time instead of being materialised whole -
/// and it costs nothing in accuracy, because the invariant above is exact: `merge` and
/// `update` never round, only `finish` does.
#[derive(Debug, Clone)]
pub struct FsumState {
    partials: Vec<f64>,
    pos_inf: bool,
    neg_inf: bool,
    // Replaces the early `return Ok(NAN)` of the old loop: with no return to take, a
    // NaN has to be remembered.
    nan: bool,
    /// Set when an `ExpBuckets` total could not be written as finite pieces. `finish` reports
    /// it exactly like partials that overflowed.
    overflow: bool,
}

impl Default for FsumState {
    fn default() -> Self {
        Self::new()
    }
}

impl FsumState {
    pub fn new() -> Self {
        FsumState {
            partials: Vec::with_capacity(64),
            pos_inf: false,
            neg_inf: false,
            nan: false,
            overflow: false,
        }
    }

    /// Folds one value in. Never allocates unless the partials genuinely grow.
    #[inline]
    pub fn update(&mut self, mut x: f64) {
        // Once a NaN has been seen the total is NaN whatever follows.
        if self.nan {
            return;
        }

        // Edge cases
        if !x.is_finite() {
            if x.is_nan() {
                self.nan = true;
                return;
            }
            if x.is_sign_positive() {
                self.pos_inf = true;
            } else {
                self.neg_inf = true;
            }
            return;
        }

        if self.partials.len() == self.partials.capacity() {
            self.partials.reserve(1);
        }

        // Main distillation loop
        unsafe {
            let len: usize = self.partials.len();
            let ptr: *mut f64 = self.partials.as_mut_ptr();
            let mut i: usize = 0usize;

            for j in 0..len {
                let y: f64 = *ptr.add(j);
                let (hi, lo) = two_sum(x, y);
                // Branchless: `lo != 0` depends on the data and mispredicts. Writing
                // unconditionally is safe because i <= j, so the slot has already been
                // read, and the reserve above guarantees len < capacity.
                *ptr.add(i) = lo;
                i += (lo != 0.0) as usize;
                x = hi;
            }
            *ptr.add(i) = x;
            self.partials.set_len(i + 1);
        }
    }

    /// Folds in a whole iterator.
    pub fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = f64>,
    {
        for x in iter {
            self.update(x);
            // The old kernel returned on the first NaN without pulling another element.
            // Breaking here keeps that, which is observable on the Python paths: the
            // element after a NaN may fail to extract, and it must still not raise.
            if self.nan {
                break;
            }
        }
    }

    /// Folds a contiguous slice in, in parallel once it is worth the split.
    ///
    /// One accumulator per chunk, merged back **in index order**: rayon's `reduce`
    /// combines in an arbitrary order, and while the total is order-independent,
    /// whether an intermediate leaves the finite range is not. Each chunk is folded by
    /// `extend_chunk`.
    ///
    /// A NaN still wins: whichever chunk sees it sets the flag, `merge` propagates it
    /// and `finish` answers `NAN` regardless of what the other chunks accumulated.
    pub fn extend_slice(&mut self, vals: &[f64]) {
        self.extend_split(vals, None);
    }

    /// `extend_slice` for a slice with nulls: the rows `valid` marks as null are skipped, and
    /// the split, the grain and the in-index-order merge are `extend_slice`'s, so a column
    /// with nulls is summed in parallel over the same machine-independent chunks.
    fn extend_slice_masked(&mut self, vals: &[f64], valid: Validity<'_>) {
        self.extend_split(vals, Some(valid));
    }

    /// The body of `extend_slice` and `extend_slice_masked`.
    fn extend_split(&mut self, vals: &[f64], valid: Option<Validity<'_>>) {
        let grain: usize = fsum_grain(vals.len());

        if vals.len() <= grain {
            self.extend_chunk(vals, valid);
            return;
        }

        let states: Vec<FsumState> = vals
            .par_chunks(grain)
            .enumerate()
            .map(|(c, chunk): (usize, &[f64])| {
                let mut state: FsumState = FsumState::new();
                state.extend_chunk(chunk, valid.map(|m: Validity<'_>| m.at(c * grain)));
                state
            })
            .collect();

        for state in &states {
            self.merge(state);
        }
    }

    /// Folds one chunk in, skipping the rows `valid` marks as null.
    ///
    /// A chunk of `FSUM_BUCKET_MIN_ROWS` rows or more goes through `ExpBuckets`: one integer
    /// add per value instead of a pass over the partials. The bucket totals depend only on
    /// which values the chunk holds, never on their order, so neither does whether the chunk
    /// overflows. A shorter chunk is `extend`, value by value, exactly as `math.fsum` sums.
    ///
    /// An infinity or a NaN goes to `update`, which owns their flags; a NaN never reaches a
    /// bucket, where its exponent bits would read as a finite value.
    fn extend_chunk(&mut self, vals: &[f64], valid: Option<Validity<'_>>) {
        if vals.len() < FSUM_BUCKET_MIN_ROWS {
            match valid {
                None => self.extend(vals.iter().copied()),
                Some(m) => self.extend(kept(vals, m)),
            }
            return;
        }

        let mut buckets: ExpBuckets = ExpBuckets::new();
        // Two loops, so the unmasked one carries no per-row validity test.
        match valid {
            None => {
                for &x in vals {
                    if x.is_finite() { buckets.add(x) } else { self.update(x) }
                }
            }
            Some(m) => {
                for (i, &x) in vals.iter().enumerate() {
                    if !m.is_set(i) {
                        continue;
                    }
                    if x.is_finite() { buckets.add(x) } else { self.update(x) }
                }
            }
        }
        buckets.drain_into(self);
    }

    /// Absorbs another accumulator without rounding: the partials of both sum exactly
    /// to the combined total, so any split of the input gives the same rounded value.
    ///
    /// What order does change is overflow. A partial can leave the finite range in one
    /// arrangement and not in another, and that is unrecoverable once it happens - so
    /// two accumulators each holding a near-`f64::MAX` total may report an overflow
    /// that one ordered pass would not.
    pub fn merge(&mut self, other: &FsumState) {
        if other.nan {
            self.nan = true;
            return;
        }
        self.pos_inf |= other.pos_inf;
        self.neg_inf |= other.neg_inf;
        self.overflow |= other.overflow;
        // `update` keeps infinities and NaNs out of the partials, so a non-finite partial
        // means `other` overflowed. Folding it in would read the infinity, and the NaN its
        // `two_sum` left beside it, as input, and answer NaN instead of the overflow.
        if other.partials.iter().any(|p: &f64| !p.is_finite()) {
            self.overflow = true;
            return;
        }
        for &p in &other.partials {
            self.update(p);
        }
    }

    /// Rounds the exact total to the nearest double. The single rounding step.
    pub fn finish(&self) -> PMFResult<f64> {
        if self.nan {
            return Ok(f64::NAN);
        }

        // Resolve infinities
        match (self.pos_inf, self.neg_inf) {
            (true, true)  => return Ok(f64::NAN),
            (true, false) => return Ok(f64::INFINITY),
            (false, true) => return Ok(f64::NEG_INFINITY),
            (false, false) => {}
        }

        if self.overflow {
            return Err(PMFError::overflow("An overflow error was encountered."));
        }

        // Final summation
        let mut n: usize = self.partials.len();
        let result: f64 = if n == 0 { 0.0 } else {
            let mut hi: f64 = self.partials[n - 1];
            let mut lo: f64 = 0.0;
            while n > 1 {
                n -= 1;
                let (s, e) = two_sum(hi, self.partials[n - 1]);
                hi = s;
                lo = e;
                if lo != 0.0 { break; }
            }
            // Round-half-even across partials
            if n > 1 && ((lo < 0.0 && self.partials[n - 2] < 0.0)
                    || (lo > 0.0 && self.partials[n - 2] > 0.0)) {
                let y: f64 = 2.0 * lo;
                let x2: f64 = hi + y;
                if y == x2 - hi { hi = x2; }
            }
            hi
        };

        // Output(s)
        // A NaN can only reach here from finite partials overflowing, since a NaN in
        // the input was answered above.
        if result.is_nan() {
            return Err(PMFError::overflow("An overflow error was encountered."));
        } else {
            return Ok(result)
        };
    }

    /// The exact total rounded to an unevaluated (hi, lo) pair: `hi` is exactly what
    /// `finish` returns; `lo` is the remainder `total − hi`, rounded once. `update(-hi)`
    /// is exact on the partials, so the pair carries the total to ~eps² relative - which
    /// is what lets a caller subtract two totals without each one's single f64 rounding
    /// dominating the difference.
    pub fn finish_pair(&self) -> PMFResult<(f64, f64)> {
        let hi: f64 = self.finish()?;
        if !hi.is_finite() {
            return Ok((hi, 0.0));
        }
        let mut rem: FsumState = self.clone();
        rem.update(-hi);
        let lo: f64 = rem.finish()?;
        Ok((hi, lo))
    }

    /// The partials themselves, whose exact sum is the running total - `None` once that total
    /// is not a finite number (a NaN, an infinity, or an overflow). For a caller that has to
    /// combine two exact totals before either is rounded, as `stats::descriptive::moments`
    /// does to form n·M2.
    pub fn exact_partials(&self) -> Option<&[f64]> {
        let finite: bool = !(self.nan || self.pos_inf || self.neg_inf || self.overflow)
            && self.partials.iter().all(|p: &f64| p.is_finite());
        finite.then_some(self.partials.as_slice())
    }

    /// Records that a piece of the total could not be written as finite doubles, as
    /// `ExpBuckets::drain_into` does for a bucket total: `finish` then reports an overflow.
    pub fn mark_overflow(&mut self) {
        self.overflow = true;
    }

    /// Folds in one number already split into its exact pair, x = h + l (`number_pair`).
    /// A float's l is zero and skipped, so it costs exactly the one `update` it always did.
    #[inline]
    pub fn update_pair(&mut self, (h, l): (f64, f64)) {
        self.update(h);
        if l != 0.0 { self.update(l); }
    }

    /// Folds in the integer `total` times 2^scale, exactly.
    ///
    /// The total is split into pieces of 53 bits or fewer. Each piece is exactly a double, and
    /// scaling it by a power of two is exact while the scale is at least −1074, as every
    /// caller's is: even the smallest piece lands on the subnormal grid. A piece that scales past
    /// `f64::MAX` sets the overflow flag instead of reaching `update` as an infinity.
    fn update_scaled(&mut self, total: i128, mut scale: i32) {
        let negative: bool = total < 0;
        let mut rest: u128 = total.unsigned_abs();
        while rest != 0 {
            let limb: u128 = rest & LIMB_MASK;
            if limb != 0 {
                let m: f64 = limb as f64; // < 2^53, so exact
                let piece: f64 = ldexp(if negative { -m } else { m }, scale);
                if piece.is_finite() {
                    self.update(piece);
                } else {
                    self.overflow = true;
                }
            }
            rest >>= 53;
            scale += 53;
        }
    }

    pub fn reset(&mut self) {
        self.partials.clear();
        self.pos_inf = false;
        self.neg_inf = false;
        self.nan = false;
        self.overflow = false;
    }
}

/// The values of `chunk` that `m` marks as present, in order. A fn rather than a closure: the
/// returned iterator borrows both arguments, and a closure cannot name that lifetime in its
/// return type.
fn kept<'a>(chunk: &'a [f64], m: Validity<'a>) -> impl Iterator<Item = f64> + 'a {
    chunk.iter().enumerate().filter(move |&(i, _)| m.is_set(i)).map(|(_, &x)| x)
}

/// Low 53 bits of a bucket total: the largest piece a double holds exactly.
const LIMB_MASK: u128 = (1u128 << 53) - 1;

/// An exact sum kept as one integer per binary exponent.
///
/// Every finite double is `m·2^(e−1075)` with |m| < 2^53 (a subnormal uses e = 1), so adding
/// one is a single integer add into bucket `e`. There is no loop over partials and no branch
/// that depends on the data. Integer addition is exact and order-free, so once
/// `drain_into` hands the totals to an `FsumState`, that state holds exactly the same
/// total as if every value had been passed to `update` one at a time.
///
/// Headroom: `drain_into` adds a carry no larger than the largest bucket, so an `i128` bucket
/// absorbs 2^73 adds of |m| < 2^53. A slice on a 64-bit machine holds at most 2^61 doubles,
/// so a caller can add up to 2^12 pieces per element before a bucket could overflow.
///
/// Takes finite values only: ±inf and NaN stay on `FsumState::update`, which owns their flags.
pub struct ExpBuckets {
    buckets: Box<[i128; 2048]>,
}

impl Default for ExpBuckets {
    fn default() -> Self {
        Self::new()
    }
}

impl ExpBuckets {
    pub fn new() -> Self {
        // Built on the heap: a 32 KB array literal would be created on the stack first and
        // then copied.
        let buckets: Box<[i128; 2048]> = vec![0i128; 2048]
            .into_boxed_slice()
            .try_into()
            .expect("exactly 2048 buckets");
        Self { buckets }
    }

    /// Adds one finite value exactly. A zero (of either sign) adds 0, so callers do not
    /// need to skip zero pieces.
    #[inline(always)]
    pub fn add(&mut self, x: f64) {
        debug_assert!(x.is_finite());
        let bits: u64 = x.to_bits();
        let biased: u64 = (bits >> 52) & 0x7ff;
        let subnormal: u64 = (biased == 0) as u64;
        // A normal value carries the implicit leading 1; a subnormal shares the scale of e = 1.
        let mant: u64 = (bits & ((1u64 << 52) - 1)) | ((1 - subnormal) << 52);
        let e: usize = (biased + subnormal) as usize;
        let sign: i64 = (bits as i64) >> 63; // 0, or -1 when negative
        let m: i64 = ((mant as i64) ^ sign) - sign;
        self.buckets[e & 0x7ff] += m as i128;
    }

    /// Moves every bucket total into `st` and clears the buckets. Bucket `e` holds a multiple
    /// of 2^(e−1075), with e >= 1, which `FsumState::update_scaled` writes as exact pieces.
    ///
    /// The totals are first carried upward, so each bucket keeps a single signed binary digit,
    /// and runs of 53 buckets are handed over as one piece each: at most ~40 pieces, largely
    /// non-overlapping. Handing over one piece per bucket, smallest exponent first, grew the
    /// partials with almost every exponent - hundreds of them on data spread over many orders
    /// of magnitude - and checked each bucket for overflow on its own, so a bucket whose total
    /// passed `f64::MAX` raised even when lower buckets brought the total back in range. Carried
    /// first, totals cancel exactly here, and a piece passes `f64::MAX` only when the whole
    /// total does.
    pub fn drain_into(&mut self, st: &mut FsumState) {
        // Truncating division rounds the carry toward zero, so `d` is in {-1, 0, 1} and the
        // carry halves at every step, dying out within ~128 buckets of the highest total.
        let mut carry: i128 = 0;
        let mut limb: i64 = 0; // the digits of buckets lo..lo + 53, digit e at bit e - lo
        let mut lo: usize = 0;
        for e in 1..2048 {
            let b: i128 = self.buckets[e];
            if b == 0 && carry == 0 {
                continue;
            }
            self.buckets[e] = 0;
            let acc: i128 = b + carry;
            carry = acc / 2;
            let d: i64 = (acc - 2 * carry) as i64;
            if d != 0 {
                if limb != 0 && e - lo >= 53 {
                    st.update_scaled(limb as i128, lo as i32 - 1075);
                    limb = 0;
                }
                // A non-empty run is never 0: its lowest digit is odd at its own bit.
                if limb == 0 {
                    lo = e;
                }
                limb += d << (e - lo);
            }
        }
        if limb != 0 {
            st.update_scaled(limb as i128, lo as i32 - 1075);
        }
        if carry != 0 {
            st.update_scaled(carry, 2048 - 1075);
        }
    }
}

/// An integer as two halves, x = hi·2^64 + lo with |hi|, |lo| < 2^64. A slice holds at most
/// 2^61 values, so each half sums in an `i128` with room to spare (below 2^125), and the
/// column's total is exactly hi_total·2^64 + lo_total. Plain integer adds, so an integer
/// column needs no floating-point split.
pub(crate) trait IntHalves: Copy + Send + Sync {
    fn halves(self) -> (i128, i128);
}

impl IntHalves for i64 {
    #[inline(always)]
    fn halves(self) -> (i128, i128) { (0, self as i128) }
}

impl IntHalves for u64 {
    #[inline(always)]
    fn halves(self) -> (i128, i128) { (0, self as i128) }
}

impl IntHalves for i128 {
    #[inline(always)]
    fn halves(self) -> (i128, i128) { (self >> 64, (self as u64) as i128) }
}

impl IntHalves for u128 {
    #[inline(always)]
    fn halves(self) -> (i128, i128) { ((self >> 64) as i128, (self as u64) as i128) }
}

/// Folds an integer column in exactly, nulls skipped.
///
/// Integer adds are exact and order-free, and the total stays below 2^189 - far inside the
/// range of `f64` - so unlike the float path no split can make an intermediate overflow:
/// chunks and rayon tasks combine in any order. The grain is still `fsum_grain`'s, so a huge
/// column queues a bounded number of tasks. A null slot's value is undefined, so it is masked
/// rather than read: its halves are ANDed with 0, a kept slot's with −1, which keeps the loop
/// branch-free and lets a column with nulls split across threads like one without.
pub(crate) fn fsum_int_into<T>(state: &mut FsumState, ca: &ChunkedArray<T>)
where
    T: PolarsNumericType,
    T::Native: IntHalves,
{
    let add = |a: (i128, i128), b: (i128, i128)| -> (i128, i128) { (a.0 + b.0, a.1 + b.1) };
    let fold = |vals: &[T::Native], valid: Option<Validity<'_>>| -> (i128, i128) {
        match valid {
            None => vals.iter().fold((0, 0), |acc, &x| add(acc, x.halves())),
            Some(m) => vals.iter().enumerate().fold((0, 0), |acc, (i, &x)| {
                let keep: i128 = -(m.is_set(i) as i128);
                let (h, l): (i128, i128) = x.halves();
                add(acc, (h & keep, l & keep))
            }),
        }
    };
    let (hi, lo): (i128, i128) = ca
        .downcast_iter()
        .map(|arr| {
            let vals: &[T::Native] = arr.values();
            // Decided per chunk: a sliced chunk can keep a bitmap with every bit set.
            let valid: Option<Validity<'_>> = arr
                .validity()
                .filter(|bm| bm.unset_bits() > 0)
                .map(|bm| {
                    let (bytes, off, _len): (&[u8], usize, usize) = bm.as_slice();
                    Validity::new(bytes, off)
                });
            let grain: usize = fsum_grain(vals.len());
            if vals.len() <= grain {
                fold(vals, valid)
            } else {
                vals.par_chunks(grain)
                    .enumerate()
                    .map(|(c, chunk): (usize, &[T::Native])| {
                        fold(chunk, valid.map(|m: Validity<'_>| m.at(c * grain)))
                    })
                    .reduce(|| (0, 0), add)
            }
        })
        .fold((0, 0), add);

    state.update_scaled(hi, 64);
    state.update_scaled(lo, 0);
}

/// Folds one numeric column into a running accumulator, nulls skipped.
///
/// Split from `fsum_series` so a column that arrives in pieces - one morsel per call -
/// keeps a single set of partials, and therefore the same exact result as the whole
/// column at once.
fn fsum_series_into(state: &mut FsumState, s: &Series) -> PolarsResult<()> {
    // `Series::cast` would *parse* a Utf8 column into floats, so the dtype has to be
    // screened first. `is_primitive_numeric()` also excludes Boolean, Decimal and the
    // temporal dtypes, none of which have a meaningful floating-point sum.
    if !s.dtype().is_primitive_numeric() {
        polars_bail!(
            InvalidOperation:
            "fsum expected a numeric column, got '{}' of dtype {}", s.name(), s.dtype()
        );
    }

    // A 64- or 128-bit integer beyond 2^53 does not survive a cast to f64, so those dtypes
    // are summed from their own values, exactly. Every other numeric dtype casts to f64
    // exactly: the same cast-and-rechunk the `special` broadcasts use, so an Int32 or
    // Float32 column arrives here as a single Float64 chunk.
    match s.dtype() {
        DataType::Int64 => fsum_int_into(state, s.i64()?),
        DataType::UInt64 => fsum_int_into(state, s.u64()?),
        DataType::Int128 => fsum_int_into(state, s.i128()?),
        DataType::UInt128 => fsum_int_into(state, s.u128()?),
        _ => {
            // `to_ca` casts and rechunks, so this is a single Float64 chunk; the loop does not
            // rely on it. A chunk's validity bitmap, when it holds nulls, marks the real slots,
            // so a column with nulls splits across threads like one without.
            let ca: Float64Chunked = <f64 as BroadcastIn>::to_ca(s)?;
            for arr in ca.downcast_iter() {
                match arr.validity().filter(|bm| bm.unset_bits() > 0) {
                    Some(bm) => {
                        let (bytes, off, _len): (&[u8], usize, usize) = bm.as_slice();
                        state.extend_slice_masked(arr.values(), Validity::new(bytes, off));
                    }
                    None => state.extend_slice(arr.values()),
                }
            }
        }
    }
    Ok(())
}

/// Exact sum of one numeric column, nulls skipped.
///
/// Two failure kinds, two channels, because the callers treat them differently:
/// the outer `PolarsResult` is a wrong dtype - a user error that must reach Python
/// as an exception on every path - while the inner `PMFResult` is the kernel's own
/// overflow, which the DataFrame and expression paths turn into a null.
fn fsum_series(s: &Series) -> PolarsResult<PMFResult<f64>> {
    let mut state: FsumState = FsumState::new();
    fsum_series_into(&mut state, s)?;
    Ok(state.finish())
}

/// Reduces every column of `df` to its exact sum, returning a one-row frame with the
/// same column names - the shape of `DataFrame::sum()`.
fn fsum_dataframe(py: Python<'_>, df: DataFrame) -> PyResult<Py<PyAny>> {
    let cells: Vec<Option<f64>> = py
        .detach(|| -> PolarsResult<Vec<Option<f64>>> {
            in_pool(|| {
                df.columns()
                    .par_iter()
                    // `?` on the dtype error fails the whole frame; `.ok()` on the kernel
                    // error nulls only this cell. That is the module rule: a Polars result
                    // never fails wholesale on a value error.
                    .map(|c| Ok(fsum_series(c.as_materialized_series())?.ok()))
                    .collect()
            })
        })
        .map_err(polars_value_err)?;

    let names: Vec<PlSmallStr> = df.get_column_names().into_iter().cloned().collect();
    one_row_frame(py, &names, Float64Chunked::from_iter_options(PlSmallStr::EMPTY, cells.into_iter()).into_series())
}

/// Reduces a LazyFrame to a one-row frame without ever holding the whole thing.
/// `collect_batches` hands the query back one morsel at a time, and each morsel is
/// folded into per-column accumulators and dropped. A batch holds about
/// `FSUM_BATCH_VALUES` values across all columns, and never fewer than
/// `FSUM_BATCH_MIN_ROWS` rows.
/// 
/// `maintain_order` stays on. The exact total does not depend on the order the values
/// arrive in, but *overflow* can: each batch is folded on its own (`extend_chunk`) and the
/// batches' totals are added in turn, so a total near `f64::MAX` can overflow in one
/// arrangement of the batches and not in another. In row order the batches, and so the
/// answer, are the same on every run. The value is always `fsum(lf.collect())`'s; near
/// `f64::MAX`, whether it raises can differ, because batches split a long column in other
/// places than `fsum_grain`'s chunks do.
fn fsum_lazyframe(py: Python<'_>, lf: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    // Names and dtypes come from a zero-row collect rather than from the first batch:
    // a predicate can filter every row away and the result must still be one row per
    // column, and a wrong dtype has to raise before any data is read.
    let head: DataFrame = lf
        .call_method1("limit", (0,))?
        .call_method0("collect")?
        .extract::<PyDataFrame>()?
        .0;

    for c in head.columns() {
        let s: &Series = c.as_materialized_series();
        if !s.dtype().is_primitive_numeric() {
            return Err(PMFError::value(format!(
                "fsum expected a numeric column, got '{}' of dtype {}", s.name(), s.dtype()
            )).into());
        }
    }

    let mut states: Vec<FsumState> = (0..head.width()).map(|_| FsumState::new()).collect();

    if lf.hasattr("collect_batches")? {
        // Sized in values, not rows: `collect_batches` buffers `chunk_size` rows of every
        // column before handing a batch over, so a fixed row count would hold
        // width x 8 MiB at once.
        let rows: usize = (FSUM_BATCH_VALUES / states.len().max(1)).max(FSUM_BATCH_MIN_ROWS);
        let kwargs: Bound<'_, PyDict> = PyDict::new(py);
        kwargs.set_item("engine", "streaming")?;
        kwargs.set_item("maintain_order", true)?;
        kwargs.set_item("chunk_size", rows)?;
        let batches: Bound<'_, PyAny> = lf.call_method("collect_batches", (), Some(&kwargs))?;

        // Read through the Arrow C stream, not batch by batch from Python: see `ArrowFrames`.
        let mut frames: ArrowFrames = ArrowFrames::new(&batches)?;
        loop {
            // Waiting for a batch and folding it both run without the GIL.
            let more: bool = py
                .detach(|| -> PolarsResult<bool> {
                    let Some(df) = frames.next_frame()? else {
                        return Ok(false);
                    };
                    in_pool(|| {
                        states
                            .par_iter_mut()
                            .zip(df.columns().par_iter())
                            .try_for_each(|(state, c)| {
                                fsum_series_into(state, c.as_materialized_series())
                            })
                    })?;
                    Ok(true)
                })
                .map_err(polars_value_err)?;
            if !more {
                break;
            }
            // The loop no longer passes through Python, so Ctrl-C is checked here.
            py.check_signals()?;
        }
    } else {
        // If collect_batches is unavailable in the installed version of polars, then
        // return an error instead of attempting to fully materialise the LazyFrame
        return Err(PMFError::runtime(
            "fsum needs LazyFrame.collect_batches to reduce a query without \
             materialising it; this polars build does not provide it."
        ).into());
    }

    // Same shape and same error rule as `fsum_dataframe`: overflow nulls one cell.
    let names: Vec<PlSmallStr> = head.get_column_names().into_iter().cloned().collect();
    let cells: Float64Chunked = Float64Chunked::from_iter_options(
        PlSmallStr::EMPTY,
        states.iter().map(|st: &FsumState| st.finish().ok()),
    );
    one_row_frame(py, &names, cells.into_series())
}

/// The list and Series fast paths, which must run *before* the frame probes.
///
/// `extract::<PyDataFrame>()` and `hasattr("_ldf")` each raise and discard an
/// `AttributeError` when they miss, and that costs more than summing a short list does -
/// so a bare list must never reach them. Returns whether `iterable` was one of these two
/// shapes; `false` leaves it for the caller to dispatch.
fn extend_state_direct(
    py: Python<'_>,
    state: &mut FsumState,
    iterable: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    // Fast path: Python list - stream elements straight into the accumulator instead
    // of collecting a throwaway `Vec<f64>` first.
    if let Ok(list) = iterable.cast::<PyList>() {
        extend_state_objects(state, list.iter().map(Ok))?;
        return Ok(true);
    }

    // Polars Series. `PySeries::extract` duck-types on the `_s` attribute, exactly like
    // `crate::utils::Arg`. It has to precede the generic iterator fallback, which would
    // otherwise sum a `pl.Series` one FFI crossing at a time - and raise on the first
    // null instead of skipping it.
    if let Ok(s) = iterable.extract::<PySeries>() {
        py.detach(|| in_pool(|| fsum_series_into(state, &s.0)))
            .map_err(polars_value_err)?;
        return Ok(true);
    }

    Ok(false)
}

/// The generic iterator fallback, for anything `extend_state_direct` declined.
///
/// Unavoidable per-element FFI crossing, but still streamed (no intermediate Vec). Both
/// the iteration step and the extraction can fail; either failure is captured and stops
/// the iterator.
fn extend_state_iter(
    state: &mut FsumState,
    iterable: &Bound<'_, PyAny>,
) -> PyResult<()> {
    extend_state_objects(state, PyIterator::from_object(iterable)?)
}

/// Folds Python numbers in one at a time, each split into its exact pair first
/// (`number_pair`), so an integer beyond 2^53 is not rounded to the nearest double before it
/// is summed. A float is its own pair, so a float list makes exactly the `update` calls it
/// always did.
///
/// The first failed step - iterating or extracting - is returned and nothing after it is
/// pulled. Nor is anything after a NaN: the element after a NaN may fail to extract, and it
/// must still not raise.
fn extend_state_objects<'py>(
    state: &mut FsumState,
    items: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
) -> PyResult<()> {
    for item in items {
        let obj: Bound<'py, PyAny> = item?;
        // A float - the commonest item by far - is its own pair; reading it directly skips
        // `number_pair`'s type probes, which cost more than the summation step itself.
        match obj.cast_exact::<PyFloat>() {
            Ok(f) => state.update(f.value()),
            Err(_) => state.update_pair(number_pair(&obj)?),
        }
        if state.nan {
            break;
        }
    }
    Ok(())
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Floating-point Sum [fsum]
/// Computes the exact floating-point sum of an iterable of values.
///
/// ## Mathematical Definition
/// Given a sequence of floating-point values `x₁, x₂, ..., xₙ`, `fsum` returns
/// the nearest IEEE 754 double to the exact infinite-precision sum:
/// 
// tex: \text{fsum}(x_1,\ldots,x_n)=\text{round}\!\left(\sum_{i=1}^{n}x_i\right)
/// ![fsum](https://codeberg.org/esuriddick/rustylab/raw/branch/main/images/equations/e848bad41a58be23.svg)
///
/// ## Arguments
/// * `iterable` — An iterable of `f64` values. Integers are summed as themselves, not
///   as their nearest floats: an integer column of any width exactly, a Python int
///   exactly up to `2**106`. A `pl.Series` reduces to a float; a `pl.DataFrame` reduces
///   to a one-row frame; a `pl.LazyFrame` is consumed in batches under the streaming
///   engine, so this function never materialises it whole. Peak memory is one batch of
///   about a million values (at least 1,024 rows, so more for a frame over 1,024 columns
///   wide), as long as the query itself streams: a `sort`, a `group_by`, or a
///   `map_batches` not marked `is_elementwise=True` must see all of its input before
///   emitting a row, and Polars holds that in memory whatever happens downstream. Row
///   order does not change the sum, so a `sort` only costs memory and can be dropped.
/// 
/// ## Returns
/// The correctly-rounded sum of all input values.
/// 
/// ## Notes
/// * Unlike `math.fsum`, which converts each integer to its nearest float before
///   summing, `fsum` sums integers as themselves. The two agree on floats and on
///   integers up to `2**53` in magnitude, and can differ beyond: `math.fsum([2**53 + 1, 1])`
///   is `9007199254740992.0`, because `2**53 + 1` is first rounded to `2**53`, while
///   `fsum([2**53 + 1, 1])` is `9007199254740994.0`, the nearest double to the exact
///   total. An integer column is exact at any width; a Python int beyond `2**106`
///   keeps its leading 106 bits exactly and has the rest rounded once.
/// * To reproduce `math.fsum` on integer input, convert first: `fsum(map(float, xs))`,
///   or `fsum(s.cast(pl.Float64))` for a `pl.Series`.
/// * A total too large for a float raises `OverflowError`, or nulls the cell in a frame or
///   an expression. A list or other iterable is summed value by value, as `math.fsum`
///   sums, so as there a representable total can still raise when a running sum on the
///   way leaves the float range: `fsum([1e308, 1e308, -1e308])` raises and
///   `fsum([1e308, -1e308, 1e308])` does not. A Polars column of 128 rows or more is
///   summed by binary exponent instead, as exact integers, so its row order does not
///   matter and it raises only when its total does:
///   `fsum(pl.Series([1e308, 1e308, -1e308] + [0.0] * 125))` is `1e308`. A column of
///   more than 16,384 rows is summed in fixed blocks and the block totals are added in
///   turn, so near the float limit one of those additions can still raise.
/// * A zero total is `0.0`, as in `math.fsum`, except that input made only of `-0.0`
///   gives `-0.0` where it is summed value by value: a list, a column under 128 rows, or
///   a longer column whose last block has fewer than 128 rows.
///
/// ## Examples
/// ```
/// >>> import polars as pl
/// >>> from rustylab import misc as rl
/// 
/// >>> rl.fsum(pl.Series([2**53 + 1, 1]))
/// 9007199254740994.0
/// 
/// >>> rl.fsum([0.1, 0.2, 0.3])
/// 0.6
/// 
/// >>> rl.fsum([1e100, -1e100, 1.0])
/// 1.0
/// 
/// >>> lf = pl.LazyFrame({"a": [1e100, 1.0, -1e100, 1.0]})
/// >>> rl.fsum(lf)
/// shape: (1, 1)
/// ┌─────┐
/// │ a   │
/// │ --- │
/// │ f64 │
/// ╞═════╡
/// │ 2.0 │
/// └─────┘
/// ```
/// 
/// ## Expression
/// `expr.misc.fsum` is a whole-column reduction: Polars hands the plugin the
/// materialised column, under the in-memory and the streaming engine alike. In
/// `group_by(...).agg(...)` that bound is one group, which is what this form is for.
///
/// For a single column too large to hold, prefer the eager `rustylab.misc.fsum` and
/// pass it the LazyFrame: it returns the same one-row frame and folds the column one
/// streamed batch at a time. `Fsum` is the third form, for a stream Polars does not
/// produce - a generator, or a file read line by line.
/// 
/// ## References
/// * [Shewchuk (1997) — Adaptive Precision Floating-Point Arithmetic](https://doi.org/10.1007/PL00009321)
#[pyfunction(name = "fsum")]
pub fn fsum_py(py: Python<'_>, iterable: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let mut state: FsumState = FsumState::new();

    // List and Series first. Both are commoner than a frame, and both would otherwise
    // pay for two failed frame probes - which is the whole per-call overhead of a short
    // list. Everything here reduces to a single float.
    if extend_state_direct(py, &mut state, iterable)? {
        let value: f64 = state.finish()?;
        return Ok(value.into_pyobject(py)?.into_any().unbind());
    }

    // Polars DataFrame: reduced column by column into a one-row frame.
    if let Ok(df) = iterable.extract::<PyDataFrame>() {
        return fsum_dataframe(py, df.0);
    }

    // Polars LazyFrame: consumed in batches, never materialised. Collected here rather
    // than through `pyo3_polars::PyLazyFrame`, which would mean enabling the `lazy`
    // feature on both `pyo3-polars` and `polars` (the latter is `default-features =
    // false`). `_ldf` is the LazyFrame's internal handle, the same duck-type
    // `PySeries` uses.
    if iterable.hasattr("_ldf")? {
        return fsum_lazyframe(py, iterable);
    }

    // Anything else iterable.
    extend_state_iter(&mut state, iterable)?;
    let value: f64 = state.finish()?;
    Ok(value.into_pyobject(py)?.into_any().unbind())
}

/// # Exact Online Sum [Fsum]
/// An exact sum you feed over time: update it as values arrive, read the total whenever
/// you like, combine accumulators built apart without rounding.
///
/// ## Description
/// `Fsum` is the online form of `fsum`: an accumulator you update as values arrive,
/// rather than a one-shot reduction. The state it carries is exact - `update` and `merge`
/// never round, only `value` does - so the answer is the nearest double to the exact total
/// however the input was split.
///
/// It exists for the two things a one-shot sum cannot do:
///
/// * **Read the total mid-stream.** `fsum` answers once, at the end. `Fsum` answers
///   whenever asked, which is what an unbounded stream or a running readout needs.
/// * **Combine sums computed apart.** `merge` absorbs another accumulator without
///   rounding, so partial totals from separate threads, processes or machines agree with
///   the double a single pass would give. Summing the *results* instead - `fsum([fsum(a),
///   fsum(b)])` - rounds twice and is a different number.
///
/// Size alone is the one reason *not* to reach for it: `fsum` takes a `pl.LazyFrame`
/// directly and pulls the batches itself, in parallel, without materialising the column
/// (see `fsum` for when the query itself does). Feed `Fsum` by hand only when the loop
/// is yours.
///
/// ## Methods
/// * `update(x)` — Add one number to the running total. An integer is added as itself,
///   not as its nearest float, as in `fsum` (see its notes on `math.fsum`).
/// * `extend(values)` — Add many at once: a list, a `pl.Series`, or anything you can
///   iterate over. Integers are taken as themselves here too. A `null` in a `pl.Series`
///   is skipped; a `None` in a plain list raises `TypeError`.
/// * `merge(other)` — Add another `Fsum`'s total into this one, losing nothing. `other`
///   is left as it was.
/// * `value()` — The total so far, correctly rounded. Reading it empties nothing, so you
///   can carry on adding afterwards. `float(acc)` is the same call.
/// * `reset()` — Throw the total away and start again from zero.
///
/// ## Returns
/// `value()` returns the correctly-rounded sum, and raises `OverflowError` on the same
/// inputs as `fsum`.
/// 
/// ## Notes
/// A NaN anywhere in the input makes the total NaN from that point on, until `reset`.
/// 
/// Splitting the input never changes the value, but it can change whether the sum
/// overflows: a total that is representable may only be reachable through a partial
/// sum that is not. `update`, and `extend` given a list or an iterable, add value by
/// value, as `math.fsum` does, so their order matters too. A `pl.Series` of 128 rows or
/// more is added by binary exponent, so its own row order does not (see `fsum`). Long
/// columns are summed in parallel over fixed-size chunks, so the split is the same on
/// every machine and every run, and `fsum` on a `pl.LazyFrame` reads its batches in row
/// order.
///
/// ## Examples
/// ```
/// >>> from rustylab import misc as rl
///
/// >>> acc = rl.Fsum()
/// >>> acc.extend([1e100, 1.0])
/// >>> acc.value()
/// 1e+100
/// >>> acc.extend([-1e100, 1.0])
/// >>> acc.value()
/// 2.0
///
/// >>> a, b = [1e100, 1.0], [-1e100, 1.0]
/// >>> rl.fsum([rl.fsum(a), rl.fsum(b)])
/// 0.0
/// >>> x, y = rl.Fsum(), rl.Fsum()
/// >>> x.extend(a)
/// >>> y.extend(b)
/// >>> x.merge(y)
/// >>> x.value()
/// 2.0
/// ```
///
/// ## References
/// * [Shewchuk (1997) — Adaptive Precision Floating-Point Arithmetic](https://doi.org/10.1007/PL00009321)
#[pyclass(name = "Fsum", module = "rustylab.misc", skip_from_py_object)]
#[derive(Debug, Clone, Default)]
pub struct Fsum {
    // Not `frozen`, unlike `optimize::RootResults`: the whole point of this object is
    // that it changes. `FsumState` is `Send`, so no `unsendable` is needed.
    state: FsumState,
}

#[pymethods]
impl Fsum {
    #[new]
    fn new() -> Self {
        Fsum { state: FsumState::new() }
    }

    /// Adds one number to the running total. An integer beyond 2^53 is added as itself, not
    /// as its nearest float.
    fn update(&mut self, x: &Bound<'_, PyAny>) -> PyResult<()> {
        self.state.update_pair(number_pair(x)?);
        Ok(())
    }

    /// Adds many numbers at once - a list, a `pl.Series`, or any iterable of numbers.
    ///
    /// A `null` in a `pl.Series` is skipped, but a `None` in a plain Python list raises
    /// `TypeError`: pass a Series when the missing values are meant to be ignored.
    /// Integers are fine. A whole frame is refused - feed it one column at a time.
    fn extend(&mut self, py: Python<'_>, iterable: &Bound<'_, PyAny>) -> PyResult<()> {
        if extend_state_direct(py, &mut self.state, iterable)? {
            return Ok(());
        }

        // A frame is not a stream of values: which column would it be? Rejecting it
        // here is clearer than letting the iterator fallback fail on a column name.
        if iterable.extract::<PyDataFrame>().is_ok() || iterable.hasattr("_ldf")? {
            return Err(PMFError::type_error(
                "Fsum.extend expected a stream of values (list, Series or iterable of \
                 floats), not a frame; feed one column at a time."
            ).into());
        }

        extend_state_iter(&mut self.state, iterable)
    }

    /// Adds another accumulator's total into this one, losing nothing.
    ///
    /// The two are combined before either is rounded, so the answer matches a single
    /// pass over both inputs. This is the reason to use `merge` rather than adding the
    /// two totals: `value()` rounds, and rounding twice gives a different number.
    ///
    /// `other` is left unchanged. An `Fsum` cannot be merged into itself.
    fn merge(&mut self, other: PyRef<'_, Fsum>) {
        self.state.merge(&other.state);
    }

    /// The total so far, rounded to the nearest float.
    ///
    /// Reading does not empty the accumulator: carry on adding afterwards and read
    /// again. Raises `OverflowError` if the running total has left the range a float can
    /// hold.
    fn value(&self) -> PyResult<f64> {
        Ok(self.state.finish()?)
    }

    /// Throws the total away and starts again from zero.
    ///
    /// A NaN or an overflow is cleared too, so a reused accumulator behaves exactly like
    /// a new one.
    fn reset(&mut self) {
        self.state.reset();
    }

    fn __float__(&self) -> PyResult<f64> {
        self.value()
    }

    fn __repr__(&self) -> String {
        match self.state.finish() {
            Ok(v)  => format!("Fsum({v:?})"),
            Err(_) => "Fsum(<overflow>)".to_string(),
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn misc_fsum_expr(inputs: &[Series]) -> PolarsResult<Series> {
    let s: &Series = &inputs[0];
    // Overflow nulls the single output cell; only a wrong dtype fails the query.
    let value: Option<f64> = expr_work(s.len(), || fsum_series(s))?.ok();
    Ok(Float64Chunked::from_iter_options(
        s.name().clone(),
        core::iter::once(value),
    ).into_series())
}