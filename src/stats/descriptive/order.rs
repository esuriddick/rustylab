//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_polars::PyDataFrame;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use polars::series::IsSorted;
use polars_arrow::array::PrimitiveArray;
use rayon::prelude::*;
use crate::constants::{
    BLEND_HUGE, BLEND_SCALE_DOWN, BLEND_SCALE_UP, BLEND_TINY, FSUM_BATCH_MIN_ROWS,
    FSUM_BATCH_VALUES, ORDER_BUFFER_MAX_VALUES, ORDER_DIGIT_BITS, ORDER_DIGIT_BITS_WIDE,
    ORDER_EXTREME_BATCH_VALUES, ORDER_FLAG_MIN_ROWS, ORDER_HIST_MAX_SLOTS, ORDER_PAR_MIN_ROWS,
};
use crate::misc::fsum::{fsum_grain, FsumState};
use crate::stats::descriptive::moments::{inline, policy_keeps, NanPolicy, Sample};
use crate::utils::{in_pool, polars_value_err, two_prod, ArrowFrames, Obs, Validity};

//-----------------------------------------------------------------------------#
// ---- EXACT ORDER STATISTICS
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
/// Parameter 'method' -> how a quantile falling between two observations is read.
///
/// The five basic spellings, `'linear'` being the default. The nine Hyndman-Fan methods would
/// be the same two order statistics under different index arithmetic, so they can be added
/// here without touching the selection engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantileMethod {
    /// Linear interpolation between the two neighbours. The default.
    Linear,
    /// The lower neighbour.
    Lower,
    /// The upper neighbour.
    Higher,
    /// The nearer neighbour, and the even rank on an exact half.
    Nearest,
    /// Half way between the two neighbours.
    Midpoint,
}

impl QuantileMethod {
    /// Turns the Python string into the enum, and rejects anything else with a message naming
    /// the five spellings that are accepted.
    ///
    /// Named `from_name` rather than `from_str` for the reason `NanPolicy::from_name` is:
    /// it cannot then be confused with, or shadowed by, `std::str::FromStr::from_str`.
    pub fn from_name(s: &str) -> PMFResult<Self> {
        match s {
            "linear" => Ok(QuantileMethod::Linear)
            ,"lower" => Ok(QuantileMethod::Lower)
            ,"higher" => Ok(QuantileMethod::Higher)
            ,"nearest" => Ok(QuantileMethod::Nearest)
            ,"midpoint" => Ok(QuantileMethod::Midpoint)
            ,other => Err(PMFError::value(format!(
                "Parameter 'method' must be one of 'linear', 'lower', 'higher', 'nearest' or \
                 'midpoint', got '{other}'."
            ))),
        }
    }
}

/// What one call wants off every column.
pub enum Request {
    /// One value per level in `q`, read with `method`.
    Quantile { q: Vec<f64>, method: QuantileMethod },
    /// The largest (`max`) or smallest observation. Ranks `n - 1` and `0`, but a running
    /// extreme answers them in one pass, so they never enter the narrowing loop.
    Extreme { max: bool },
}

/// One call, resolved: what to select and what to do with a missing observation.
pub struct Select {
    pub request: Request,
    pub policy: NanPolicy,
    /// Public name of the function selecting, for the error messages.
    pub caller: &'static str,
}

impl Select {
    /// How many numbers one column answers with.
    pub fn width(&self) -> usize {
        match &self.request {
            Request::Quantile { q, .. } => q.len(),
            Request::Extreme { .. } => 1,
        }
    }

    /// `Some(true)` for `max`, `Some(false)` for `min`, `None` for a quantile.
    pub fn extreme(&self) -> Option<bool> {
        match self.request {
            Request::Extreme { max } => Some(max),
            Request::Quantile { .. } => None,
        }
    }
}

//-----------------------------------------------------------------------------#
// ---- THE ORDER-PRESERVING KEY
//-----------------------------------------------------------------------------#
/// One observation as an unsigned integer that sorts the way the observation does, plus the
/// inverse of that map.
///
/// Selection runs on the key rather than on the value for two reasons. An `Int64` column of
/// nanosecond timestamps then selects on the integers themselves rather than on the 256-wide
/// grid of their nearest doubles - the concern `Obs` and `fold_int` already address for the
/// sums. And because the map is invertible, a key narrowed until every bit is fixed *is* the
/// answer: nothing has to be kept while the passes run, which is what bounds the pass count
/// at `KEY_BITS / bits` whatever the data.
///
/// `SortKey: Obs` so that `split` is available at the end: the two endpoints are blended from
/// their exact `(hi, lo)` pairs, not from a value already rounded to a double.
pub(crate) trait SortKey: Obs {
    /// The unsigned integer the order is read off.
    type Key: Copy + Ord + Send + Sync;

    /// Width of that key in bits.
    const KEY_BITS: u32;

    /// The key with every bit clear: the prefix before any digit is fixed.
    const ZERO_KEY: Self::Key;

    /// Whether this type can hold a NaN at all, so an integer column pays nothing for the test.
    const MAY_BE_NAN: bool;

    /// The order-preserving key: `sort_key(a) <= sort_key(b)` exactly when `a <= b`.
    fn sort_key(self) -> Self::Key;

    /// The observation a key came from.
    fn from_key(k: Self::Key) -> Self;

    /// Bits `[shift, shift + bits)` of `k`, as a bucket index.
    fn digit(k: Self::Key, shift: u32, bits: u32) -> usize;

    /// `prefix` with `d` written into bits `[shift, shift + bits)`.
    fn set_digit(prefix: Self::Key, shift: u32, d: usize) -> Self::Key;

    /// Whether `k` agrees with `prefix` on every bit at or above `shift`. Vacuously true at
    /// `KEY_BITS`, which is how the first pass sees every row with one branch and no special
    /// case.
    fn matches(k: Self::Key, prefix: Self::Key, shift: u32) -> bool;

    /// How many low bits can differ between `a` and `b`: one past the highest bit that does.
    fn differing_bits(a: Self::Key, b: Self::Key) -> u32;

    /// `k` with every bit below `shift` cleared.
    fn clear_below(k: Self::Key, shift: u32) -> Self::Key;

    /// Whether this observation is a float NaN, which the module counts as missing.
    fn is_missing(self) -> bool;
}

impl SortKey for f64 {
    type Key = u64;
    const KEY_BITS: u32 = 64;
    const ZERO_KEY: u64 = 0;
    const MAY_BE_NAN: bool = true;

    #[inline(always)]
    fn sort_key(self) -> u64 {
        // -0.0 and +0.0 are the same observation and must not get different keys, or the
        // in-memory and the streamed path could disagree about which one a rank holds.
        // `self + 0.0` is +0.0 for both and leaves every other value untouched, exactly.
        // A NaN never reaches here: it is counted as missing first.
        let b: u64 = (self + 0.0).to_bits();
        // A negative double's bits grow as the value falls, so they are inverted; a
        // non-negative one only needs its sign bit set, to sort above every negative.
        if b >> 63 == 1 { !b } else { b | 1 << 63 }
    }

    #[inline(always)]
    fn from_key(k: u64) -> f64 {
        f64::from_bits(if k >> 63 == 1 { k & !(1 << 63) } else { !k })
    }

    #[inline(always)]
    fn digit(k: u64, shift: u32, bits: u32) -> usize {
        ((k >> shift) & ((1u64 << bits) - 1)) as usize
    }

    #[inline(always)]
    fn set_digit(prefix: u64, shift: u32, d: usize) -> u64 {
        prefix | ((d as u64) << shift)
    }

    #[inline(always)]
    fn matches(k: u64, prefix: u64, shift: u32) -> bool {
        shift >= 64 || (k >> shift) == (prefix >> shift)
    }

    #[inline(always)]
    fn is_missing(self) -> bool {
        self.is_nan()
    }

    #[inline(always)]
    fn differing_bits(a: u64, b: u64) -> u32 {
        64 - (a ^ b).leading_zeros()
    }

    #[inline(always)]
    fn clear_below(k: u64, shift: u32) -> u64 {
        if shift >= 64 { 0 } else { (k >> shift) << shift }
    }
}

/// The integer keys: a two's-complement signed integer sorts once its sign bit is flipped, and
/// an unsigned one already sorts. Both are exact at any width, which is the point.
macro_rules! int_sort_key {
    ($t:ty, $u:ty, $bits:expr, $flip:expr) => {
        impl SortKey for $t {
            type Key = $u;
            const KEY_BITS: u32 = $bits;
            const ZERO_KEY: $u = 0;
            const MAY_BE_NAN: bool = false;

            #[inline(always)]
            fn sort_key(self) -> $u { (self as $u) ^ $flip }

            #[inline(always)]
            fn from_key(k: $u) -> $t { (k ^ $flip) as $t }

            #[inline(always)]
            fn digit(k: $u, shift: u32, bits: u32) -> usize {
                ((k >> shift) & (((1 as $u) << bits) - 1)) as usize
            }

            #[inline(always)]
            fn set_digit(prefix: $u, shift: u32, d: usize) -> $u {
                prefix | ((d as $u) << shift)
            }

            #[inline(always)]
            fn matches(k: $u, prefix: $u, shift: u32) -> bool {
                shift >= $bits || (k >> shift) == (prefix >> shift)
            }

            #[inline(always)]
            fn is_missing(self) -> bool { false }

            #[inline(always)]
            fn differing_bits(a: $u, b: $u) -> u32 {
                $bits - (a ^ b).leading_zeros()
            }

            #[inline(always)]
            fn clear_below(k: $u, shift: u32) -> $u {
                if shift >= $bits { 0 } else { (k >> shift) << shift }
            }
        }
    };
}

int_sort_key!(i64, u64, 64, 1u64 << 63);
int_sort_key!(u64, u64, 64, 0u64);
int_sort_key!(i128, u128, 128, 1u128 << 127);
int_sort_key!(u128, u128, 128, 0u128);

/// The narrow dtypes select on the key of their widened value: `f32` on `f64`'s, the narrow
/// integers on `i64`'s. Both widenings are exact and order-preserving, so the key - and with it
/// every rank, every histogram digit and every answer - is the one the cast column had; only the
/// cast, a copy of the whole column, is gone. `-0.0` and NaN go through `f64`'s own rules.
macro_rules! widened_sort_key {
    ($t:ty, $w:ty) => {
        impl SortKey for $t {
            type Key = <$w as SortKey>::Key;
            const KEY_BITS: u32 = <$w as SortKey>::KEY_BITS;
            const ZERO_KEY: Self::Key = <$w as SortKey>::ZERO_KEY;
            const MAY_BE_NAN: bool = <$w as SortKey>::MAY_BE_NAN;

            #[inline(always)]
            fn sort_key(self) -> Self::Key { (self as $w).sort_key() }

            // Every key that reaches here came from a `$t`, so narrowing it back is exact.
            #[inline(always)]
            fn from_key(k: Self::Key) -> $t { <$w as SortKey>::from_key(k) as $t }

            #[inline(always)]
            fn digit(k: Self::Key, shift: u32, bits: u32) -> usize {
                <$w as SortKey>::digit(k, shift, bits)
            }

            #[inline(always)]
            fn set_digit(prefix: Self::Key, shift: u32, d: usize) -> Self::Key {
                <$w as SortKey>::set_digit(prefix, shift, d)
            }

            #[inline(always)]
            fn matches(k: Self::Key, prefix: Self::Key, shift: u32) -> bool {
                <$w as SortKey>::matches(k, prefix, shift)
            }

            #[inline(always)]
            fn differing_bits(a: Self::Key, b: Self::Key) -> u32 {
                <$w as SortKey>::differing_bits(a, b)
            }

            #[inline(always)]
            fn clear_below(k: Self::Key, shift: u32) -> Self::Key {
                <$w as SortKey>::clear_below(k, shift)
            }

            #[inline(always)]
            fn is_missing(self) -> bool { (self as $w).is_missing() }
        }
    };
}

widened_sort_key!(f32, f64);
widened_sort_key!(i8, i64);
widened_sort_key!(i16, i64);
widened_sort_key!(i32, i64);
widened_sort_key!(u8, i64);
widened_sort_key!(u16, i64);
widened_sort_key!(u32, i64);

/// An item of a Python list already split into its exact pair (`Sample::Pairs`), so that a list
/// holding an integer past 2^53 selects on the integer and not on its nearest double.
///
/// `h` decides and `l` breaks the tie, which is exactly numeric order: `|l|` is below half an
/// ulp of `h`, so no `l` can outweigh a difference in `h`. A list is always materialised, so
/// this key's eight narrowing passes are never run - only `sort_key` is, inside
/// `select_nth_unstable_by_key`.
impl SortKey for (f64, f64) {
    type Key = u128;
    const KEY_BITS: u32 = 128;
    const ZERO_KEY: u128 = 0;
    const MAY_BE_NAN: bool = true;

    #[inline(always)]
    fn sort_key(self) -> u128 {
        ((f64::sort_key(self.0) as u128) << 64) | (f64::sort_key(self.1) as u128)
    }

    #[inline(always)]
    fn from_key(k: u128) -> (f64, f64) {
        (f64::from_key((k >> 64) as u64), f64::from_key(k as u64))
    }

    #[inline(always)]
    fn digit(k: u128, shift: u32, bits: u32) -> usize {
        ((k >> shift) & ((1u128 << bits) - 1)) as usize
    }

    #[inline(always)]
    fn set_digit(prefix: u128, shift: u32, d: usize) -> u128 {
        prefix | ((d as u128) << shift)
    }

    #[inline(always)]
    fn matches(k: u128, prefix: u128, shift: u32) -> bool {
        shift >= 128 || (k >> shift) == (prefix >> shift)
    }

    #[inline(always)]
    fn is_missing(self) -> bool {
        self.0.is_nan()
    }

    #[inline(always)]
    fn differing_bits(a: u128, b: u128) -> u32 {
        128 - (a ^ b).leading_zeros()
    }

    #[inline(always)]
    fn clear_below(k: u128, shift: u32) -> u128 {
        if shift >= 128 { 0 } else { (k >> shift) << shift }
    }
}

//-----------------------------------------------------------------------------#
// ---- RANKS AND INTERPOLATION
//-----------------------------------------------------------------------------#
/// `x_lo + w·(x_hi − x_lo)`, rounded once from the exact value.
///
/// Written as `x_lo + w·x_hi − w·x_lo` rather than through the difference, which can overflow
/// between two finite endpoints. Every term is an exact pair, `two_prod` keeps each product
/// exact, and `FsumState` rounds the total once, so nothing is lost when the two sides nearly
/// cancel - the case double-double arithmetic gets wrong, because its error is relative to the
/// operands rather than to the result.
///
/// Equal endpoints return without arithmetic, which is what keeps a run of one infinity on
/// that infinity. A single infinite endpoint pulls every interior point onto it, and two
/// opposite ones have no such point, so IEEE arithmetic on the weights already says the right
/// thing: `inf`, `-inf` or NaN.
fn blend(lo: (f64, f64), hi: (f64, f64), w: f64) -> f64 {
    if w == 0.0 || lo == hi {
        return lo.0 + lo.1;
    }
    if !(lo.0.is_finite() && hi.0.is_finite()) {
        return (1.0 - w) * lo.0 + w * hi.0;
    }
    let big: f64 = lo.0.abs().max(hi.0.abs());
    let scale: f64 = if big > BLEND_HUGE {
        BLEND_SCALE_DOWN
    } else if big < BLEND_TINY {
        BLEND_SCALE_UP
    } else {
        1.0
    };
    let lo: (f64, f64) = (lo.0 * scale, lo.1 * scale);
    let hi: (f64, f64) = (hi.0 * scale, hi.1 * scale);

    let mut total: FsumState = FsumState::new();
    total.update_pair(lo);
    for a in [hi.0, hi.1, -lo.0, -lo.1] {
        let (p, e): (f64, f64) = two_prod(w, a);
        total.update(p);
        total.update(e);
    }
    // The scale leaves room for three times the larger endpoint, so `finish` cannot overflow.
    total.finish().unwrap_or(f64::NAN) / scale
}

/// The two ranks `method` reads for level `q` out of `n` observations, and the weight between
/// them. The two are the same rank whenever the level lands exactly on an observation, and for
/// every method that does not interpolate.
///
/// The virtual index is `q·(n - 1)`, formed and floored in plain `f64` rather than exactly, and
/// that is deliberate. `q` is itself only the nearest double to the level the caller meant, so
/// the exact product of that double by `n - 1` is the wrong thing to floor: for `q = 1/3` and
/// `n = 7` it is 1.99999999999999988898, and flooring it would read rank 1 where the caller
/// plainly asked for rank 2. Rounding the product first recovers the intent.
fn rank_pair(q: f64, n: u64, method: QuantileMethod) -> (u64, u64, f64) {
    let last: f64 = (n - 1) as f64;
    let h: f64 = q * last;
    // `q` is in [0; 1] and `last` is finite, so `h` is too: the clamp cannot meet a NaN.
    let fl: f64 = h.floor().clamp(0.0, last);
    let frac: f64 = h - fl;
    let lo: u64 = (fl as u64).min(n - 1);
    let up: u64 = if frac > 0.0 { (lo + 1).min(n - 1) } else { lo };

    match method {
        QuantileMethod::Linear => (lo, up, frac),
        QuantileMethod::Lower => (lo, lo, 0.0),
        QuantileMethod::Higher => (up, up, 0.0),
        // A single rank is the midpoint of itself.
        QuantileMethod::Midpoint => (lo, up, if lo == up { 0.0 } else { 0.5 }),
        QuantileMethod::Nearest => {
            // `np.around`'s rule: the nearer rank, and the even one when the level falls
            // exactly half way between two observations.
            let up_is_nearer: bool = if frac > 0.5 {
                true
            } else if frac < 0.5 {
                false
            } else {
                lo % 2 == 1
            };
            let r: u64 = if up_is_nearer { up } else { lo };
            (r, r, 0.0)
        }
    }
}

/// One requested level resolved against `n`: the two ranks it reads - as indices into
/// `Plan::ranks` - and the weight between them.
#[derive(Debug, Clone, Copy)]
struct Resolved {
    lo: usize,
    hi: usize,
    w: f64,
}

/// What a column of `n` kept observations has to look up: the distinct ranks, in increasing
/// order, and for each requested level the two of them it blends.
///
/// Deduplicating is what keeps the pass count independent of `len(q)`: neighbouring levels
/// share endpoints, every level shares the first pass, and the ranks that do diverge are
/// narrowed side by side.
struct Plan {
    ranks: Vec<u64>,
    targets: Vec<Resolved>,
}

impl Plan {
    /// `None` when there is nothing to select: not one observation survived.
    fn new(n: u64, sel: &Select) -> Option<Plan> {
        if n == 0 {
            return None;
        }
        let reads: Vec<(u64, u64, f64)> = match &sel.request {
            Request::Extreme { max } => {
                let r: u64 = if *max { n - 1 } else { 0 };
                vec![(r, r, 0.0)]
            }
            Request::Quantile { q, method } => {
                q.iter().map(|&level: &f64| rank_pair(level, n, *method)).collect()
            }
        };

        // `place_ranks` and the narrowing passes both want the ranks sorted and distinct.
        let mut ranks: Vec<u64> =
            reads.iter().flat_map(|&(lo, hi, _): &(u64, u64, f64)| [lo, hi]).collect();
        ranks.sort_unstable();
        ranks.dedup();
        let at = |r: u64| -> usize { ranks.partition_point(|&x: &u64| x < r) };
        let targets: Vec<Resolved> = reads
            .iter()
            .map(|&(lo, hi, w): &(u64, u64, f64)| Resolved { lo: at(lo), hi: at(hi), w })
            .collect();
        Some(Plan { ranks, targets })
    }

    /// Blends each level's two endpoints, back in the order the caller asked for the levels.
    fn read<X: Obs>(&self, picked: &[X]) -> Vec<f64> {
        self.targets
            .iter()
            .map(|t: &Resolved| blend(picked[t.lo].split(), picked[t.hi].split(), t.w))
            .collect()
    }
}

/// Places each of `want` at its own index, exactly, without sorting the rest, and reads them.
///
/// The selection runs on the sort keys themselves, computed once per observation by the caller,
/// rather than on the observations through `select_nth_unstable_by_key`, which would recompute
/// the key of both sides of every comparison - for `f64` an add, a bit cast and a branch each.
/// The key map is order-preserving and `from_key` inverts it, so the ranks and the values read
/// back are the same.
///
/// `want` arrives sorted and distinct. A caller on the crate pool gets the splits in
/// `place_ranks`; one off it (a column of at most `INLINE_MAX_ROWS`) is too short to split.
fn select_in_memory<K: Ord + Copy + Send>(keys: &mut [K], want: &[u64]) -> Vec<K> {
    place_ranks(keys, 0, want, &|k: &K| *k);
    want.iter().map(|&r: &u64| keys[r as usize]).collect()
}

/// `select_in_memory` on the observations themselves, ordered through `sort_key`: the same
/// ranks, so the same picks. For the 128-bit integers, whose key is one XOR away, keeping the
/// values measured faster than copying the keys out (3.1 against 3.5 ms for a 1M-row median).
fn select_values_in_memory<X: SortKey>(vals: &mut [X], want: &[u64]) -> Vec<X> {
    place_ranks(vals, 0, want, &|x: &X| x.sort_key());
    want.iter().map(|&r: &u64| vals[r as usize]).collect()
}

/// Partitions about the middle wanted rank and recurses into the two sides, so that k ranks
/// cost O(n·log k): each level of the recursion touches every value at most once, where
/// walking the ranks in order would pass over the remaining tail k times. `base` is the rank
/// of `keys[0]`, and `key` the order: the identity on keys, `sort_key` on observations.
///
/// The two sides share no value, so they can run side by side. Each one only reorders its own
/// slice, and an order statistic does not depend on how that went, so the answer cannot depend
/// on the number of threads.
fn place_ranks<T, K, F>(keys: &mut [T], base: u64, want: &[u64], key: &F)
where
    T: Copy + Send,
    K: Ord,
    F: Fn(&T) -> K + Sync,
{
    if want.is_empty() {
        return;
    }
    let mid: usize = want.len() / 2;
    let r: u64 = want[mid];
    let i: usize = (r - base) as usize;
    let (below, _, above) = keys.select_nth_unstable_by_key(i, key);
    if want.len() > 1 && below.len().min(above.len()) >= ORDER_PAR_MIN_ROWS {
        rayon::join(
            || place_ranks(below, base, &want[..mid], key),
            || place_ranks(above, r + 1, &want[mid + 1..], key),
        );
    } else {
        place_ranks(below, base, &want[..mid], key);
        place_ranks(above, r + 1, &want[mid + 1..], key);
    }
}

//-----------------------------------------------------------------------------#
// ---- READING ONE COLUMN
//-----------------------------------------------------------------------------#
/// Walks the kept observations of one column and returns how many were missing.
///
/// A null is skipped through the Arrow validity bitmap and a NaN counted as missing, which is
/// `MomentsAcc::admit`'s rule to the letter - the two engines have to agree on which rows are
/// observations, or a mean and a median would be taken over different samples. An integer
/// column compiles the NaN test away through `MAY_BE_NAN`.
fn for_each_kept<T, F>(ca: &ChunkedArray<T>, mut f: F) -> u64
where
    T: PolarsNumericType,
    T::Native: SortKey,
    F: FnMut(T::Native),
{
    let nulls: usize = ca.null_count();
    let mut missing: u64 = nulls as u64;
    for arr in ca.downcast_iter() {
        let vals: &[T::Native] = arr.values();
        // A chunk's own bitmap decides; `nulls == 0` means no chunk has one worth reading.
        let valid: Option<Validity<'_>> = if nulls == 0 {
            None
        } else {
            arr.validity().map(|bm| {
                let (bytes, off, _len): (&[u8], usize, usize) = bm.as_slice();
                Validity::new(bytes, off)
            })
        };
        match valid {
            None if !T::Native::MAY_BE_NAN => vals.iter().for_each(|&v: &T::Native| f(v)),
            None => {
                for &v in vals.iter() {
                    if v.is_missing() {
                        missing += 1;
                    } else {
                        f(v);
                    }
                }
            }
            Some(m) => {
                for (i, &v) in vals.iter().enumerate() {
                    if !m.is_set(i) {
                        continue;
                    }
                    if v.is_missing() {
                        missing += 1;
                    } else {
                        f(v);
                    }
                }
            }
        }
    }
    missing
}

/// The arithmetic every in-memory route ends in: apply `nan_policy`, work out the ranks, place
/// them, and blend the endpoints. `keys` - one sort key per kept observation - is reordered in
/// the process, and the picked keys are turned back into observations with `from_key`.
fn values_select<X: SortKey>(keys: &mut [X::Key], missing: u64, sel: &Select) -> PMFResult<Vec<f64>> {
    let n: u64 = keys.len() as u64;
    select_with(n, missing, sel, |ranks: &[u64]| {
        select_in_memory(keys, ranks).into_iter().map(X::from_key).collect()
    })
}

/// `values_select` for observations kept as themselves rather than as keys (`ca_select`'s
/// 128-bit route). The same policy, the same plan and the same ranks.
fn raw_select<X: SortKey>(vals: &mut [X], missing: u64, sel: &Select) -> PMFResult<Vec<f64>> {
    let n: u64 = vals.len() as u64;
    select_with(n, missing, sel, |ranks: &[u64]| select_values_in_memory(vals, ranks))
}

/// What `values_select` and `raw_select` share: `pick` places the plan's ranks among `n` kept
/// observations and returns them in rank order.
fn select_with<X: SortKey>(
    n: u64,
    missing: u64,
    sel: &Select,
    pick: impl FnOnce(&[u64]) -> Vec<X>,
) -> PMFResult<Vec<f64>> {
    let w: usize = sel.width();
    if !policy_keeps(missing, sel.policy)? {
        return Ok(vec![f64::NAN; w]);
    }
    let Some(plan) = Plan::new(n, sel) else {
        // No observation: NaN, as `mean` and `var` answer an empty sample. Never a null - in
        // this module a null cell means an overflow, and a selection cannot overflow.
        return Ok(vec![f64::NAN; w]);
    };
    let picked: Vec<X> = pick(&plan.ranks);
    Ok(plan.read(&picked))
}

/// Copies Polars' sorted flags back onto a sample, which lost them on the way in: a Series
/// crosses into Rust as its field and its arrays, with no statistics.
///
/// An expression plugin loses them the same way and has no Python object to read them from,
/// so `sorted_select` only ever fires on the eager `Series` and `DataFrame` routes.
pub fn restore_sorted(a: &Bound<'_, PyAny>, sample: &mut Sample) -> PyResult<()> {
    fn flag_of(flags: &Bound<'_, PyAny>) -> PyResult<IsSorted> {
        let on = |key: &str| -> PyResult<bool> { flags.get_item(key)?.is_truthy() };
        Ok(if on("SORTED_ASC")? {
            IsSorted::Ascending
        } else if on("SORTED_DESC")? {
            IsSorted::Descending
        } else {
            IsSorted::Not
        })
    }

    match sample {
        // `_s` tells a Series from an iterable, and from a NumPy array's unrelated `flags`.
        Sample::Column(s) if a.hasattr("_s")? => {
            s.set_sorted_flag(flag_of(&a.getattr("flags")?)?);
        }
        Sample::Frame(df) if df.height() >= ORDER_FLAG_MIN_ROWS => {
            let flags: Bound<'_, PyAny> = a.getattr("flags")?;
            // SAFETY: a statistics flag changes no column's length, name or dtype.
            for c in unsafe { df.columns_mut_retain_schema() }.iter_mut() {
                let sorted: IsSorted = flag_of(&flags.get_item(c.name().as_str())?)?;
                c.set_sorted_flag(sorted);
            }
        }
        _ => {}
    }
    Ok(())
}

/// The extreme key of one slice and how many of its values are NaN. A null is skipped through
/// `valid` and left for the caller to count, which already knows how many there are.
fn scan_extreme<X: SortKey>(
    vals: &[X],
    valid: Option<Validity<'_>>,
    max: bool,
) -> (Option<X::Key>, u64) {
    match (valid, max) {
        (None, false) => scan_best::<X, false>(vals, None),
        (None, true) => scan_best::<X, true>(vals, None),
        (Some(m), false) => scan_best::<X, false>(vals, Some(m)),
        (Some(m), true) => scan_best::<X, true>(vals, Some(m)),
    }
}

/// `scan_extreme` for a slice with nulls, one row at a time. Baseline x86-64 cannot run the
/// bytewise fold below on several keys at once, and there this loop measured faster.
#[inline(always)]
fn scan_masked<X: SortKey, const MAX: bool>(vals: &[X], valid: Validity<'_>) -> (Option<X::Key>, u64) {
    let mut best: Option<X::Key> = None;
    let mut missing: u64 = 0;
    for (i, &v) in vals.iter().enumerate() {
        if !valid.is_set(i) {
            continue;
        }
        if v.is_missing() {
            missing += 1;
            continue;
        }
        let k: X::Key = v.sort_key();
        best = Some(match best {
            None => k,
            Some(b) => if MAX { b.max(k) } else { b.min(k) },
        });
    }
    (best, missing)
}

/// `scan_masked` as a branch-free fold: a null or a NaN stands in for the seed, as a NaN does
/// in `scan_dense`, and the bitmap is read a byte - eight rows - at a time into eight separate
/// running extremes, which AVX2 keeps side by side. The extreme of the same keys, however they
/// were grouped, and the same NaN count, so the same answer as the loop above. A null is not
/// counted: the caller already knows how many there are.
#[inline(always)]
fn scan_masked_bytewise<X: SortKey, const MAX: bool>(
    vals: &[X],
    valid: Validity<'_>,
) -> (Option<X::Key>, u64) {
    let pick = |b: X::Key, k: X::Key| -> X::Key { if MAX { b.max(k) } else { b.min(k) } };
    let Some(first) = (0..vals.len()).position(|i: usize| valid.is_set(i) && !vals[i].is_missing())
    else {
        // No observation at all: count the NaNs among the rows that hold a value.
        let nan: usize = (0..vals.len()).filter(|&i| valid.is_set(i)).count();
        return (None, nan as u64);
    };
    let seed: X::Key = vals[first].sort_key();
    // Every row before `first` that holds a value is a NaN.
    let mut missing: u64 = (0..first).filter(|&i| valid.is_set(i)).count() as u64;
    let mut best: X::Key = seed;
    let rest: &[X] = &vals[first..];
    let valid: Validity<'_> = valid.at(first);
    let one = |i: usize, best: &mut X::Key, missing: &mut u64| {
        let set: bool = valid.is_set(i);
        let miss: bool = rest[i].is_missing();
        *best = pick(*best, if set & !miss { rest[i].sort_key() } else { seed });
        *missing += (set & miss) as u64;
    };

    // The rows up to the first whole byte, then whole bytes, then what is left.
    let lead: usize = valid.lead().min(rest.len());
    for i in 0..lead {
        one(i, &mut best, &mut missing);
    }
    let body: usize = (rest.len() - lead) / 8;
    let mut lanes: [X::Key; 8] = [seed; 8];
    let mut nan: [u64; 8] = [0; 8];
    for (&byte, chunk) in valid.bytes_from(lead)[..body]
        .iter()
        .zip(rest[lead..lead + body * 8].chunks_exact(8))
    {
        for lane in 0..8 {
            let set: bool = (byte >> lane) & 1 == 1;
            let miss: bool = chunk[lane].is_missing();
            lanes[lane] = pick(lanes[lane], if set & !miss { chunk[lane].sort_key() } else { seed });
            nan[lane] += (set & miss) as u64;
        }
    }
    for lane in 0..8 {
        best = pick(best, lanes[lane]);
        missing += nan[lane];
    }
    for i in lead + body * 8..rest.len() {
        one(i, &mut best, &mut missing);
    }
    (Some(best), missing)
}

/// `scan_extreme` for a slice with no null: a fold with no `Option` and no branch, which the
/// compiler can vectorise. The first observation's key seeds it and stands in for every later
/// NaN, so a NaN can never win - and the seed is itself an observation, so standing in cannot
/// change the extreme either. A slice of nothing but NaNs reports `None`.
#[inline(always)]
fn scan_dense<X: SortKey, const MAX: bool>(vals: &[X]) -> (Option<X::Key>, u64) {
    let Some(first) = vals.iter().position(|v: &X| !v.is_missing()) else {
        return (None, vals.len() as u64);
    };
    let seed: X::Key = vals[first].sort_key();
    let (best, missing): (X::Key, u64) = vals[first..].iter().fold(
        (seed, first as u64),
        |(b, m): (X::Key, u64), &v: &X| {
            let miss: bool = v.is_missing();
            let k: X::Key = if miss { seed } else { v.sort_key() };
            (if MAX { b.max(k) } else { b.min(k) }, m + miss as u64)
        },
    );
    (Some(best), missing)
}

/// The branch-free folds compiled for AVX2, which has the 64-bit compare they need to run on
/// several keys at once; baseline x86-64 (SSE2) has none. The same keys either way, so the same
/// extreme.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_avx2<X: SortKey, const MAX: bool>(
    vals: &[X],
    valid: Option<Validity<'_>>,
) -> (Option<X::Key>, u64) {
    match valid {
        None => scan_dense::<X, MAX>(vals),
        Some(m) => scan_masked_bytewise::<X, MAX>(vals, m),
    }
}

/// Picks the fastest scan this CPU can run, as `MomentsAcc::fold_slice` does.
#[inline]
fn scan_best<X: SortKey, const MAX: bool>(vals: &[X], valid: Option<Validity<'_>>) -> (Option<X::Key>, u64) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected on this CPU just above.
        return unsafe { scan_avx2::<X, MAX>(vals, valid) };
    }
    match valid {
        None => scan_dense::<X, MAX>(vals),
        Some(m) => scan_masked::<X, MAX>(vals, m),
    }
}

/// Two `scan_extreme` results as one. The order does not matter: the extreme of a set of keys
/// does not depend on how it was split.
fn merge_extreme<K: Ord>(a: (Option<K>, u64), b: (Option<K>, u64), max: bool) -> (Option<K>, u64) {
    let best: Option<K> = match (a.0, b.0) {
        (Some(x), Some(y)) => Some(if max { x.max(y) } else { x.min(y) }),
        (x, None) => x,
        (None, y) => y,
    };
    (best, a.1 + b.1)
}

/// The extreme key of a column and how many observations were missing, nulls and NaNs alike:
/// `MomentsAcc::admit`'s rule, as in `for_each_kept`.
///
/// Scanned across the pool, one task per chunk and one per `fsum_grain` rows within it, so a
/// short column - a group of a `group_by`, say - stays on the calling thread. A column of at most
/// `INLINE_MAX_ROWS` is scanned without rayon at all, because it may be reduced off the pool.
fn extreme_of<T>(ca: &ChunkedArray<T>, max: bool) -> (Option<<T::Native as SortKey>::Key>, u64)
where
    T: PolarsNumericType,
    T::Native: SortKey,
{
    let nulls: usize = ca.null_count();
    let scan = |arr: &PrimitiveArray<T::Native>| -> (Option<<T::Native as SortKey>::Key>, u64) {
        let vals: &[T::Native] = arr.values();
        // A chunk's own bitmap decides; `nulls == 0` means no chunk has one worth reading.
        let valid: Option<Validity<'_>> = if nulls == 0 {
            None
        } else {
            arr.validity().map(|bm| {
                let (bytes, off, _len): (&[u8], usize, usize) = bm.as_slice();
                Validity::new(bytes, off)
            })
        };
        let grain: usize = fsum_grain(vals.len());
        if vals.len() <= grain {
            return scan_extreme(vals, valid, max);
        }
        vals.par_chunks(grain)
            .enumerate()
            .map(|(c, chunk): (usize, &[T::Native])| {
                scan_extreme(chunk, valid.map(|m: Validity<'_>| m.at(c * grain)), max)
            })
            .reduce(|| (None, 0), |a, b| merge_extreme(a, b, max))
    };
    let (best, nan): (Option<<T::Native as SortKey>::Key>, u64) = if inline(ca.len()) {
        // Every chunk is within the grain, so `scan` stays sequential too.
        ca.downcast_iter().map(scan).fold((None, 0), |a, b| merge_extreme(a, b, max))
    } else {
        let arrays: Vec<_> = ca.downcast_iter().collect();
        arrays.par_iter().map(|arr| scan(arr)).reduce(|| (None, 0), |a, b| merge_extreme(a, b, max))
    };
    (best, nan + nulls as u64)
}

/// The number an extreme key reports, NaN when no observation survived.
fn extreme_value<X: SortKey>(best: Option<X::Key>) -> f64 {
    best.map_or(f64::NAN, |k: X::Key| {
        let p: (f64, f64) = X::from_key(k).split();
        p.0 + p.1
    })
}

/// The selection of a column Polars has flagged as sorted, read straight off it: nothing is
/// copied, and each rank costs one lookup. `None` sends the column down the ordinary route.
///
/// A flagged column holds its nulls together at one end and, in a float column, its NaNs next
/// to them on the high side of the order, so the observations are one contiguous run. The only
/// search is for the edge of the NaN run, and the ranks then index that run directly: from its
/// start when ascending and from its end when descending. `Plan` and `blend` read the result, so
/// the answer is the one the ordinary route gives.
///
/// `Series.set_sorted` can flag layouts `sort` never produces, such as a NaN at the low end or
/// nulls between the values. Those are detected and left to the ordinary route, which is correct
/// for them. Values that are not actually sorted cannot be detected without reading them all,
/// so here, as in Polars, the flag is taken at its word.
fn sorted_select<T>(ca: &ChunkedArray<T>, sel: &Select) -> Option<PMFResult<Vec<f64>>>
where
    T: PolarsNumericType,
    T::Native: SortKey,
{
    let descending: bool = match ca.is_sorted_flag() {
        IsSorted::Ascending => false,
        IsSorted::Descending => true,
        IsSorted::Not => return None,
    };

    // The non-null rows, which have to be contiguous for an index to mean a rank.
    let (start, end): (usize, usize) = match (ca.first_non_null(), ca.last_non_null()) {
        (Some(first), Some(last)) => (first, last + 1),
        _ => (0, 0),
    };
    if end - start != ca.len() - ca.null_count() {
        return None;
    }

    // The observations inside them: a NaN sorts above every number, so it closes an ascending
    // run and opens a descending one. The end where the observations belong has to hold one,
    // or the flag does not describe this layout: `set_sorted` can flag a NaN at the wrong end,
    // and a column iterated out of a Series holds its nulls as NaN. An all-NaN column lands
    // here too, and the ordinary route answers it.
    let (mut lo, mut hi): (usize, usize) = (start, end);
    if T::Native::MAY_BE_NAN && start < end {
        if ca.get(if descending { end - 1 } else { start })?.is_missing() {
            return None;
        }
        let (mut a, mut b): (usize, usize) = (start, end);
        while a < b {
            let mid: usize = a + (b - a) / 2;
            if ca.get(mid)?.is_missing() == descending {
                a = mid + 1;
            } else {
                b = mid;
            }
        }
        if descending {
            lo = a;
        } else {
            hi = a;
        }
        if lo < hi && (ca.get(lo)?.is_missing() || ca.get(hi - 1)?.is_missing()) {
            return None;
        }
    }

    let n: u64 = (hi - lo) as u64;
    let w: usize = sel.width();
    match policy_keeps(ca.len() as u64 - n, sel.policy) {
        Err(e) => return Some(Err(e)),
        Ok(false) => return Some(Ok(vec![f64::NAN; w])),
        Ok(true) => {}
    }
    let Some(plan) = Plan::new(n, sel) else {
        return Some(Ok(vec![f64::NAN; w]));
    };
    let picked: Option<Vec<T::Native>> = plan
        .ranks
        .iter()
        .map(|&r: &u64| ca.get(if descending { hi - 1 - r as usize } else { lo + r as usize }))
        .collect();
    Some(Ok(plan.read(&picked?)))
}

/// `series_select` past the dtype screen, for a column of `X` in however many chunks.
fn ca_select<T>(ca: &ChunkedArray<T>, sel: &Select) -> PMFResult<Vec<f64>>
where
    T: PolarsNumericType,
    T::Native: SortKey,
{
    if let Some(out) = sorted_select(ca, sel) {
        return out;
    }

    // `min` and `max` need no selection at all: one pass keeping the extreme key answers
    // them, exactly, whatever the integer width - which `MomentsAcc`'s rounded `lo`/`hi`
    // cannot do once a value stops round-tripping through f64.
    if let Some(max) = sel.extreme() {
        let (best, missing): (Option<<T::Native as SortKey>::Key>, u64) = extreme_of(ca, max);
        if !policy_keeps(missing, sel.policy)? {
            return Ok(vec![f64::NAN]);
        }
        return Ok(vec![extreme_value::<T::Native>(best)]);
    }

    // A quantile needs the observations themselves: a selection reorders what it is given, and
    // a `ChunkedArray`'s values cannot be reordered in place, so the kept ones are copied out
    // once - as their sort keys, the same size as the values for every dtype but the narrow
    // ones, which take the 8 bytes their cast column would have. For a frame that is one copy
    // per column, held only while that column is being selected.
    //
    // The 128-bit integers are the exception: their key is one XOR, so there is nothing to save
    // by computing it once, and moving 16-byte keys measured slower than moving the values.
    if std::mem::size_of::<T::Native>() == 16 {
        let mut vals: Vec<T::Native> = Vec::with_capacity(ca.len() - ca.null_count());
        let missing: u64 = for_each_kept(ca, |v: T::Native| vals.push(v));
        return raw_select(&mut vals, missing, sel);
    }
    let mut keys: Vec<<T::Native as SortKey>::Key> = Vec::with_capacity(ca.len() - ca.null_count());
    let missing: u64 = for_each_kept(ca, |v: T::Native| keys.push(v.sort_key()));
    values_select::<T::Native>(&mut keys, missing, sel)
}

/// Select-and-read in one call, for a column that arrives whole.
///
/// The eager `Column` and `Frame` routes and every expression plugin enter the engine through
/// here, so none of them can drift from the streamed path: both define the order through
/// `SortKey::sort_key` and nothing else.
///
/// Two failure kinds, two channels, as in `series_moments`: the outer `PolarsResult` is a
/// wrong dtype, the inner `PMFResult` a `raise` policy meeting a missing value.
pub fn series_select(s: &Series, sel: &Select) -> PolarsResult<PMFResult<Vec<f64>>> {
    if !s.dtype().is_primitive_numeric() {
        polars_bail!(
            InvalidOperation:
            "{} expected a numeric column, got '{}' of dtype {}", sel.caller, s.name(), s.dtype()
        );
    }
    // An integer past 2^53 does not survive a cast to f64, so the 64- and 128-bit dtypes select
    // on their own values. The narrow dtypes select on their own values too, through the key of
    // their widened value (`widened_sort_key!`): the same key a cast would give, without the
    // copy. `acc_for` has the same arms, so the streamed and the materialised route select on
    // the same key. Only what is left (`Float16`) is cast; Polars can drop the sorted flag
    // across a cast, and a cast cannot reorder anything, so it is carried over.
    Ok(match s.dtype() {
        DataType::Int8 => ca_select(s.i8()?, sel),
        DataType::Int16 => ca_select(s.i16()?, sel),
        DataType::Int32 => ca_select(s.i32()?, sel),
        DataType::UInt8 => ca_select(s.u8()?, sel),
        DataType::UInt16 => ca_select(s.u16()?, sel),
        DataType::UInt32 => ca_select(s.u32()?, sel),
        DataType::Int64 => ca_select(s.i64()?, sel),
        DataType::UInt64 => ca_select(s.u64()?, sel),
        DataType::Int128 => ca_select(s.i128()?, sel),
        DataType::UInt128 => ca_select(s.u128()?, sel),
        DataType::Float32 => ca_select(s.f32()?, sel),
        DataType::Float64 => ca_select(s.f64()?, sel),
        _ => {
            let mut cast: Series = s.cast(&DataType::Float64)?;
            cast.set_sorted_flag(s.is_sorted_flag());
            ca_select(cast.f64()?, sel)
        }
    })
}

/// `sorted_select` on its own, for a column whose dtype needs no cast: O(log n), and free of
/// rayon, so `order_select` tries it on the calling thread before paying to enter the pool.
/// `None` when the flag is unset, does not describe the layout, or the dtype would need a cast;
/// the ordinary route then runs `sorted_select` again as its first step, and answers the same.
fn series_sorted_select(s: &Series, sel: &Select) -> PolarsResult<Option<PMFResult<Vec<f64>>>> {
    if s.is_sorted_flag() == IsSorted::Not {
        return Ok(None);
    }
    Ok(match s.dtype() {
        DataType::Int8 => sorted_select(s.i8()?, sel),
        DataType::Int16 => sorted_select(s.i16()?, sel),
        DataType::Int32 => sorted_select(s.i32()?, sel),
        DataType::UInt8 => sorted_select(s.u8()?, sel),
        DataType::UInt16 => sorted_select(s.u16()?, sel),
        DataType::UInt32 => sorted_select(s.u32()?, sel),
        DataType::Int64 => sorted_select(s.i64()?, sel),
        DataType::UInt64 => sorted_select(s.u64()?, sel),
        DataType::Int128 => sorted_select(s.i128()?, sel),
        DataType::UInt128 => sorted_select(s.u128()?, sel),
        DataType::Float32 => sorted_select(s.f32()?, sel),
        DataType::Float64 => sorted_select(s.f64()?, sel),
        _ => None,
    })
}

/// `series_select` for a Python list kept as exact pairs (`Sample::Pairs`). There is no dtype
/// to reject, so the only failure is the `raise` policy.
fn pairs_select(pairs: &[(f64, f64)], sel: &Select) -> PMFResult<Vec<f64>> {
    let mut keys: Vec<u128> = Vec::with_capacity(pairs.len());
    let mut missing: u64 = 0;
    // A missing item is stored as (NaN, 0) by `list_sample`, exactly as a null is counted.
    for &p in pairs.iter() {
        if p.0.is_nan() {
            missing += 1;
        } else {
            keys.push(p.sort_key());
        }
    }

    if let Some(max) = sel.extreme() {
        if !policy_keeps(missing, sel.policy)? {
            return Ok(vec![f64::NAN]);
        }
        let best: Option<u128> = if max { keys.iter().copied().max() } else { keys.iter().copied().min() };
        return Ok(vec![extreme_value::<(f64, f64)>(best)]);
    }
    values_select::<(f64, f64)>(&mut keys, missing, sel)
}

//-----------------------------------------------------------------------------#
// ---- THE STREAMING NARROWING PASSES
//-----------------------------------------------------------------------------#
/// One prefix being narrowed, and the wanted ranks that fall inside it.
///
/// `fixed_above` is the bit position above which `prefix` is already decided: `KEY_BITS`
/// before the first pass, falling by at least the digit width each time, and `0` once the key
/// is pinned.
struct Node<X: SortKey> {
    prefix: X::Key,
    fixed_above: u32,
    /// Kept observations known to sit strictly below `prefix`.
    below: u64,
    /// Kept observations sharing `prefix`.
    count: u64,
    /// Indices into `Plan::ranks` of the ranks inside this node.
    want: Vec<usize>,
    /// This pass's counters, or `None` when the node is buffering instead.
    hist: Option<Vec<u64>>,
    /// The keys of the values sharing `prefix`, when the budget allowed holding them or they
    /// fit its table. Keys rather than values: `fold_ca` has already computed them, and
    /// `select_in_memory` selects on them.
    buffer: Option<Vec<X::Key>>,
}

impl<X: SortKey> Node<X> {
    /// Prepares a node for the next pass. A bucket small enough to hold is buffered and
    /// finished in memory - which is what turns four passes into two on real data - and a
    /// larger one gets another histogram. The budget is for the whole column, so a call asking
    /// for many levels narrows most of them by histogram rather than holding a buffer each.
    fn open(&mut self, bits: u32, budget: &mut u64) {
        // A bucket no larger than the table it would otherwise get costs no more to hold, and
        // holding it is that node's last pass, so the budget need not cover it.
        let no_larger: bool = self.count <= 1u64 << bits;
        if no_larger || self.count <= *budget {
            *budget = budget.saturating_sub(self.count);
            self.hist = None;
            self.buffer = Some(Vec::with_capacity(self.count as usize));
        } else {
            self.hist = Some(vec![0u64; 1usize << bits]);
            self.buffer = None;
        }
    }
}

/// Files one key into this pass: a bump of its node's histogram, or a push onto its buffer.
/// `nodes` is in key order and their prefixes are disjoint, so the only node that can hold `k`
/// is the last one whose prefix does not exceed it.
#[inline(always)]
fn route<X: SortKey>(nodes: &mut [Node<X>], bits: u32, k: X::Key) {
    let at: usize = nodes.partition_point(|node: &Node<X>| node.prefix <= k);
    if at == 0 {
        return;
    }
    let node: &mut Node<X> = &mut nodes[at - 1];
    if !X::matches(k, node.prefix, node.fixed_above) {
        return;
    }
    if let Some(h) = node.hist.as_mut() {
        h[X::digit(k, node.fixed_above - bits, bits)] += 1;
    } else if let Some(b) = node.buffer.as_mut() {
        b.push(k);
    }
}

/// One column's streaming selection: the nodes still being narrowed, and what has been pinned.
///
/// This is the resumable form of a selection, the way `MomentsAcc` is the resumable form of
/// `Moments`: it absorbs one streamed batch at a time and holds counters, plus whatever keys the
/// buffer allowance (`budget`) lets it keep.
struct OrderAcc<X: SortKey> {
    bits: u32,
    caller: &'static str,
    /// `Some(max)` for `min`/`max`, which short-circuit the whole narrowing loop.
    extreme: Option<bool>,
    /// True during the first pass, the only one that counts rows.
    counting: bool,
    n: u64,
    missing: u64,
    /// How many values this column may buffer in one pass.
    budget: u64,
    /// The extreme key seen - `min` and `max`, in one pass.
    best: Option<X::Key>,
    /// The smallest and largest key of the counting pass, read once when it closes.
    span: Option<(X::Key, X::Key)>,
    nodes: Vec<Node<X>>,
    /// Known once the first pass has counted `n`.
    plan: Option<Plan>,
    /// The key pinned for each of `plan.ranks`.
    found: Vec<Option<X::Key>>,
    /// Set when the column answers NaN without selecting: no observation, or a missing value
    /// under `propagate`.
    nan: bool,
    /// The keys the counting pass has seen, kept for as long as they fit `budget` - the same
    /// allowance a later pass may buffer, so the bound on memory is unchanged. A column that fits
    /// is selected in memory when that pass closes, and the query is read once instead of at
    /// least twice. Dropped, and its memory released, the moment the column outgrows the budget.
    spec: Option<Vec<X::Key>>,
}

impl<X: SortKey> OrderAcc<X> {
    fn new(bits: u32, budget: u64, extreme: Option<bool>, caller: &'static str) -> Self {
        // The first pass is one node with nothing fixed, so its histogram is both the top
        // digit's and - through `counting` - the count of every kept observation. `min` and
        // `max` narrow nothing and never build it: 512 KiB a column, zeroed for nothing.
        let root = || Node::<X> {
            prefix: X::ZERO_KEY,
            fixed_above: X::KEY_BITS,
            below: 0,
            count: 0,
            want: Vec::new(),
            hist: Some(vec![0u64; 1usize << bits]),
            buffer: None,
        };
        Self {
            bits,
            caller,
            extreme,
            counting: true,
            n: 0,
            missing: 0,
            budget,
            best: None,
            span: None,
            // `min` and `max` narrow nothing, so they start with no node at all.
            nodes: if extreme.is_some() { Vec::new() } else { vec![root()] },
            plan: None,
            found: Vec::new(),
            nan: false,
            // The whole allowance is reserved once, so the buffer never grows by copying itself
            // - a doubling `push` would briefly hold one and a half allowances. An allocation
            // this size is mapped on demand: only the pages the keys reach become resident.
            spec: extreme.is_none().then(|| Vec::with_capacity(usize::try_from(budget).unwrap_or(usize::MAX))),
        }
    }

    /// Folds one batch of one column into whatever this pass is collecting.
    ///
    /// A histogram pass is deliberately single-threaded within a batch. Splitting it across
    /// rayon would mean a private copy of every histogram per chunk - half a mebibyte each -
    /// which is exactly the memory this design exists to avoid; the parallelism comes from the
    /// columns instead (`stream_once`), and a histogram bump costs about a nanosecond a row
    /// either way. `min` and `max` hold no histogram, so they scan the batch across the pool.
    fn fold_ca<T>(&mut self, ca: &ChunkedArray<T>) -> PolarsResult<()>
    where
        T: PolarsNumericType<Native = X>,
    {
        // `min` and `max` are answered in the one pass they take, so this always counts.
        if let Some(max) = self.extreme {
            let (best, missing): (Option<X::Key>, u64) = extreme_of(ca, max);
            self.best = merge_extreme((self.best, 0), (best, 0), max).0;
            self.n += ca.len() as u64 - missing;
            self.missing += missing;
            return Ok(());
        }

        let bits: u32 = self.bits;
        let counting: bool = self.counting;
        let budget: usize = usize::try_from(self.budget).unwrap_or(usize::MAX);
        let n: &mut u64 = &mut self.n;
        let span: &mut Option<(X::Key, X::Key)> = &mut self.span;
        let nodes: &mut Vec<Node<X>> = &mut self.nodes;

        // Whether this batch still fits the speculative buffer is decided once, for the whole
        // batch, so that neither loop below tests it per row. The rows that are not null bound
        // the keys the batch can add, so a batch that passes cannot overfill the reservation.
        if counting
            && let Some(held) = self.spec.as_ref()
            && held.len() + (ca.len() - ca.null_count()) > budget
        {
            // This column outgrows the budget and takes the narrowing passes. The histogram
            // the earlier batches skipped is built from the keys held - the same rows, so the
            // same counts - and they are released.
            for &k in held.iter() {
                route(nodes, bits, k);
            }
            self.spec = None;
        }

        let missing: u64 = if let Some(held) = self.spec.as_mut().filter(|_| counting) {
            // The column still fits: its keys are all this pass keeps, and no histogram is
            // built unless it stops fitting. Never reallocates: the whole allowance was
            // reserved up front.
            for_each_kept(ca, |v: X| {
                *n += 1;
                let k: X::Key = v.sort_key();
                *span = Some(match *span {
                    None => (k, k),
                    Some((a, b)) => (a.min(k), b.max(k)),
                });
                held.push(k);
            })
        } else {
            for_each_kept(ca, |v: X| {
                if counting {
                    *n += 1;
                }
                let k: X::Key = v.sort_key();
                if counting {
                    *span = Some(match *span {
                        None => (k, k),
                        Some((a, b)) => (a.min(k), b.max(k)),
                    });
                }
                route(nodes, bits, k);
            })
        };
        if counting {
            self.missing += missing;
        }
        Ok(())
    }

    /// The guard on re-reading the query: every pass but the first has to see the rows the
    /// previous pass counted.
    fn changed(&self) -> PMFError {
        PMFError::runtime(format!(
            "{} reads the LazyFrame once per narrowing pass, and this query did not return \
             the same rows twice; collect it first, or make the source deterministic.",
            self.caller
        ))
    }

    /// Reads one finished node. A buffered bucket is selected in memory; a histogrammed one is
    /// split into the buckets its wanted ranks fell into. The last level pins the key
    /// outright - every bit is then fixed, so every survivor is the same value and `from_key`
    /// gives it without anything having been stored.
    fn close(
        &mut self,
        node: Node<X>,
        ranks: &[u64],
        bits: u32,
        next: &mut Vec<Node<X>>,
    ) -> PMFResult<()> {
        if let Some(mut buf) = node.buffer {
            if buf.len() as u64 != node.count {
                return Err(self.changed());
            }
            // Everything in the buffer sits between `below` and `below + count`, so a wanted
            // rank is its own position inside it.
            let mut local: Vec<(u64, usize)> =
                node.want.iter().map(|&i: &usize| (ranks[i] - node.below, i)).collect();
            local.sort_unstable();
            let wanted: Vec<u64> = local.iter().map(|&(r, _): &(u64, usize)| r).collect();
            for (&(_, i), k) in local.iter().zip(select_in_memory(&mut buf, &wanted)) {
                self.found[i] = Some(k);
            }
            return Ok(());
        }

        let hist: Vec<u64> = node.hist.expect("a node either buffers or histograms");
        let total: u64 = hist.iter().sum();
        if total != node.count {
            return Err(self.changed());
        }
        let shift: u32 = node.fixed_above - bits;
        let mut below: u64 = node.below;
        // `want` is sorted by rank, so each bucket takes the next run of it.
        let mut from: usize = 0;
        for (d, &c) in hist.iter().enumerate() {
            if from == node.want.len() {
                break;
            }
            if c == 0 {
                continue;
            }
            let to: usize =
                from + node.want[from..].partition_point(|&i: &usize| ranks[i] < below + c);
            if to > from {
                let want: &[usize] = &node.want[from..to];
                let prefix: X::Key = X::set_digit(node.prefix, shift, d);
                if shift == 0 {
                    for &i in want {
                        self.found[i] = Some(prefix);
                    }
                } else {
                    next.push(Node {
                        prefix,
                        fixed_above: shift,
                        below,
                        count: c,
                        want: want.to_vec(),
                        hist: None,
                        buffer: None,
                    });
                }
                from = to;
            }
            below += c;
        }
        Ok(())
    }

    /// Closes one pass and says whether another is needed.
    fn advance(&mut self, sel: &Select) -> PMFResult<bool> {
        if self.counting {
            self.counting = false;
            // Taken here so that every way out of the counting pass releases it.
            let spec: Option<Vec<X::Key>> = self.spec.take();
            if !policy_keeps(self.missing, sel.policy)? {
                // `propagate` meeting a missing value: NaN, and the remaining passes are
                // skipped entirely - the one place this engine is cheaper than it looks.
                self.nan = true;
                self.nodes.clear();
                return Ok(false);
            }
            // `min` and `max` were answered by the running extreme as the rows went past.
            if self.extreme.is_some() {
                self.nan = self.n == 0;
                return Ok(false);
            }
            let Some(plan) = Plan::new(self.n, sel) else {
                self.nan = true;
                self.nodes.clear();
                return Ok(false);
            };
            // The whole column fit the budget during the counting pass: select it now and skip
            // every further pass. The same keys and the same `select_in_memory` a buffered node
            // ends in, so the same answer the narrowing passes reach. A column that outgrew it
            // had `spec` dropped in `fold_ca`, with its histogram rebuilt there, so a `spec`
            // still here holds every kept key - and the histogram holds none of them.
            if let Some(mut keys) = spec {
                debug_assert_eq!(keys.len() as u64, self.n);
                self.found = select_in_memory(&mut keys, &plan.ranks).into_iter().map(Some).collect();
                self.plan = Some(plan);
                self.nodes.clear();
                return Ok(false);
            }
            self.found = vec![None; plan.ranks.len()];
            let root: &mut Node<X> = &mut self.nodes[0];
            root.count = self.n;
            root.want = (0..plan.ranks.len()).collect();
            self.plan = Some(plan);
        }

        // Cloned so that `close` can write `found` while the ranks are read; a handful of
        // integers, one clone per pass.
        let ranks: Vec<u64> = self.plan.as_ref().expect("a plan once the first pass closed").ranks.clone();
        let bits: u32 = self.bits;
        let mut next: Vec<Node<X>> = Vec::new();
        for node in core::mem::take(&mut self.nodes) {
            self.close(node, &ranks, bits, &mut next)?;
        }
        // Every kept key shares the bits above `aligned`, so a histogram of any of them would
        // land in one bucket: the next pass starts below them. Rounded up to a whole digit so
        // the remaining passes still end exactly on bit 0, and held at one digit so that a
        // constant column still gets the pass that reads it.
        if let Some((a, b)) = self.span.take() {
            let aligned: u32 = X::differing_bits(a, b).max(1).div_ceil(bits) * bits;
            for node in next.iter_mut() {
                if aligned < node.fixed_above {
                    node.prefix = X::clear_below(a, aligned);
                    node.fixed_above = aligned;
                }
            }
        }
        let mut budget: u64 = self.budget;
        for node in next.iter_mut() {
            node.open(bits, &mut budget);
        }
        self.nodes = next;
        Ok(!self.nodes.is_empty())
    }

    /// The numbers this column answers with, once no pass is left.
    fn finish(&self, sel: &Select) -> PMFResult<Vec<f64>> {
        let w: usize = sel.width();
        if self.nan {
            return Ok(vec![f64::NAN; w]);
        }
        if self.extreme.is_some() {
            return Ok(vec![extreme_value::<X>(self.best)]);
        }
        let plan: &Plan = self.plan.as_ref().expect("a plan once the first pass closed");
        let picked: Vec<X> = self
            .found
            .iter()
            .map(|k: &Option<X::Key>| {
                k.map(X::from_key).ok_or_else(|| {
                    PMFError::runtime(format!("{} left an order statistic unpinned", self.caller))
                })
            })
            .collect::<PMFResult<Vec<X>>>()?;
        Ok(plan.read(&picked))
    }
}

/// One column's accumulator, type-erased so that a frame of mixed dtypes is driven by one
/// loop. Dispatch is once per batch, never per row.
trait ColumnSelect: Send {
    fn fold(&mut self, s: &Series) -> PolarsResult<()>;
    fn advance(&mut self, sel: &Select) -> PMFResult<bool>;
    fn finish(&self, sel: &Select) -> PMFResult<Vec<f64>>;
}

macro_rules! impl_column_select {
    ($x:ty, $get:ident, $dtype:ident) => {
        impl ColumnSelect for OrderAcc<$x> {
            fn fold(&mut self, s: &Series) -> PolarsResult<()> {
                self.fold_ca(s.cast(&DataType::$dtype)?.$get()?)
            }
            fn advance(&mut self, sel: &Select) -> PMFResult<bool> {
                OrderAcc::advance(self, sel)
            }
            fn finish(&self, sel: &Select) -> PMFResult<Vec<f64>> {
                OrderAcc::finish(self, sel)
            }
        }
    };
}

impl_column_select!(i64, i64, Int64);
impl_column_select!(u64, u64, UInt64);
impl_column_select!(i128, i128, Int128);
impl_column_select!(u128, u128, UInt128);
// The narrow dtypes read each batch in its own dtype, where the cast is a no-op, and select on
// the key of their widened value (`widened_sort_key!`).
impl_column_select!(i8, i8, Int8);
impl_column_select!(i16, i16, Int16);
impl_column_select!(i32, i32, Int32);
impl_column_select!(u8, u8, UInt8);
impl_column_select!(u16, u16, UInt16);
impl_column_select!(u32, u32, UInt32);
impl_column_select!(f32, f32, Float32);

/// `f64` is the catch-all: every other numeric dtype casts to it exactly.
impl ColumnSelect for OrderAcc<f64> {
    fn fold(&mut self, s: &Series) -> PolarsResult<()> {
        self.fold_ca(s.cast(&DataType::Float64)?.f64()?)
    }
    fn advance(&mut self, sel: &Select) -> PMFResult<bool> {
        OrderAcc::advance(self, sel)
    }
    fn finish(&self, sel: &Select) -> PMFResult<Vec<f64>> {
        OrderAcc::finish(self, sel)
    }
}

/// The digit width one pass fixes, read off the frame's width alone so that it does not depend
/// on how many threads ran or how the scan was split.
fn digit_bits(k: usize) -> u32 {
    let narrow: usize = 1usize << ORDER_DIGIT_BITS;
    if k.max(1).saturating_mul(narrow) <= ORDER_HIST_MAX_SLOTS {
        ORDER_DIGIT_BITS
    } else {
        ORDER_DIGIT_BITS_WIDE
    }
}

/// One column's accumulator, chosen from its dtype. The arms are `series_select`'s, so the
/// streamed and the materialised route select on the same key for the same column.
fn acc_for(
    dtype: &DataType,
    bits: u32,
    budget: u64,
    sel: &Select,
    caller: &'static str,
) -> PolarsResult<Box<dyn ColumnSelect>> {
    if !dtype.is_primitive_numeric() {
        polars_bail!(InvalidOperation: "{} expected a numeric column, got dtype {}", caller, dtype);
    }
    let e: Option<bool> = sel.extreme();
    Ok(match dtype {
        DataType::Int8 => Box::new(OrderAcc::<i8>::new(bits, budget, e, caller)),
        DataType::Int16 => Box::new(OrderAcc::<i16>::new(bits, budget, e, caller)),
        DataType::Int32 => Box::new(OrderAcc::<i32>::new(bits, budget, e, caller)),
        DataType::UInt8 => Box::new(OrderAcc::<u8>::new(bits, budget, e, caller)),
        DataType::UInt16 => Box::new(OrderAcc::<u16>::new(bits, budget, e, caller)),
        DataType::UInt32 => Box::new(OrderAcc::<u32>::new(bits, budget, e, caller)),
        DataType::Float32 => Box::new(OrderAcc::<f32>::new(bits, budget, e, caller)),
        DataType::Int64 => Box::new(OrderAcc::<i64>::new(bits, budget, e, caller)),
        DataType::UInt64 => Box::new(OrderAcc::<u64>::new(bits, budget, e, caller)),
        DataType::Int128 => Box::new(OrderAcc::<i128>::new(bits, budget, e, caller)),
        DataType::UInt128 => Box::new(OrderAcc::<u128>::new(bits, budget, e, caller)),
        _ => Box::new(OrderAcc::<f64>::new(bits, budget, e, caller)),
    })
}

/// One execution of the query, folded batch by batch into the accumulators, so the data is
/// never materialised.
///
/// `maintain_order` is off, unlike `lazy_reduce`'s. A histogram and an order statistic are
/// both order-free; the sums keep row order only because *whether an overflow is reported*
/// depends on which rows land in a bucket together, and nothing here can overflow. The batch
/// is sized in values (`batch_values`) rather than rows for `lazy_reduce`'s reason:
/// `collect_batches` buffers `chunk_size` rows of every column before handing a batch over.
fn stream_once(
    py: Python<'_>,
    lf: &Bound<'_, PyAny>,
    accs: &mut [&mut Box<dyn ColumnSelect>],
    batch_values: usize,
    caller: &'static str,
) -> PyResult<()> {
    if !lf.hasattr("collect_batches")? {
        // If collect_batches is unavailable in the installed version of polars, then return an
        // error instead of attempting to fully materialise the LazyFrame.
        return Err(PMFError::runtime(format!(
            "{caller} needs LazyFrame.collect_batches to select from a query without \
             materialising it; this polars build does not provide it."
        ))
        .into());
    }
    let rows: usize = (batch_values / accs.len().max(1)).max(FSUM_BATCH_MIN_ROWS);
    let kwargs: Bound<'_, PyDict> = PyDict::new(py);
    kwargs.set_item("engine", "streaming")?;
    kwargs.set_item("maintain_order", false)?;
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
                    accs.par_iter_mut()
                        .zip(df.columns().par_iter())
                        .try_for_each(|(acc, c)| acc.fold(c.as_materialized_series()))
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
    Ok(())
}

/// Selects from a LazyFrame by narrowing an integer key one digit at a time, so the data is
/// never materialised and peak memory is one batch plus a counter table per level being narrowed.
///
/// The query is executed once per pass: the first counts the rows and histograms the top
/// digit, and each later one narrows the buckets the wanted ranks fell into. A key is pinned
/// in `KEY_BITS / bits` passes at worst - four for a 64-bit key, eight for a 128-bit one -
/// usually in two, because a bucket small enough to hold is buffered and finished in memory,
/// and in one when a column's every key fit its share of `ORDER_BUFFER_MAX_VALUES` during the
/// first (`OrderAcc::spec`). Because the query is re-read, it has to be reproducible; each pass
/// checks its counts against the previous one's and fails loudly if it is not.
fn lazy_select(py: Python<'_>, lf: &Bound<'_, PyAny>, sel: &Select) -> PyResult<Vec<Vec<f64>>> {
    let caller: &'static str = sel.caller;
    // The dtypes, from a zero-row collect: each column's accumulator has to be built for its
    // own key width before any data arrives. (`sample_from` already read the names this way;
    // having `Sample::Lazy` carry its head frame would save this second empty query.)
    let head: DataFrame = lf
        .call_method1("limit", (0,))?
        .call_method0("collect")?
        .extract::<PyDataFrame>()?
        .0;
    let k: usize = head.width();
    let bits: u32 = digit_bits(k);
    let budget: u64 = (ORDER_BUFFER_MAX_VALUES / k.max(1) as u64).max(1);
    let mut accs: Vec<Box<dyn ColumnSelect>> = head
        .columns()
        .iter()
        .map(|c: &Column| acc_for(c.dtype(), bits, budget, sel, caller))
        .collect::<PolarsResult<Vec<Box<dyn ColumnSelect>>>>()
        .map_err(polars_value_err)?;
    // `min` and `max` keep no histogram, so the batch is the only memory they hold, and each
    // batch costs a fixed ~40 us to hand over and fan out: they read in larger ones.
    let batch_values: usize = if sel.extreme().is_some() {
        ORDER_EXTREME_BATCH_VALUES
    } else {
        FSUM_BATCH_VALUES
    };

    // A key cannot take more passes than it has digits; one more means the source moved.
    let limit: usize = (128 / bits) as usize + 1;
    // The columns still being narrowed, in frame order. Once one finishes it is neither read
    // nor advanced again, which is what lets a column that answered NaN in the first pass stand
    // beside one that needs four, and what spares a real scan from re-reading it.
    let mut query: Bound<'_, PyAny> = lf.clone();
    let mut active: Vec<usize> = (0..accs.len()).collect();
    for pass in 0..=limit {
        if pass == limit {
            return Err(PMFError::runtime(format!(
                "{caller} did not pin every order statistic within {limit} passes over the \
                 LazyFrame; the query does not appear to return the same rows twice."
            ))
            .into());
        }
        let mut reading: Vec<&mut Box<dyn ColumnSelect>> = accs
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| active.binary_search(i).is_ok())
            .map(|(_, acc)| acc)
            .collect();
        stream_once(py, &query, &mut reading, batch_values, caller)?;
        // Closing a pass can select from every column's buffer, which on a wide frame is most
        // of the work, so it runs on the pool with the GIL released. The outcomes are read back
        // in frame order, so which column a `raise` reports does not depend on the threads.
        // `min` and `max` close in a comparison per column, less than entering the pool costs.
        let closed: Vec<PMFResult<bool>> = if sel.extreme().is_some() {
            reading.iter_mut().map(|acc| acc.advance(sel)).collect()
        } else {
            py.detach(|| in_pool(|| reading.par_iter_mut().map(|acc| acc.advance(sel)).collect()))
        };
        let mut unfinished: Vec<usize> = Vec::with_capacity(active.len());
        for (&i, outcome) in active.iter().zip(closed) {
            if outcome.map_err(PyErr::from)? {
                unfinished.push(i);
            }
        }
        if unfinished.is_empty() {
            break;
        }
        if unfinished.len() < active.len() {
            // By position, not by name: `select` reads a name like `^x$` as a regex.
            let nth: Bound<'_, PyAny> =
                py.import("polars")?.call_method1("nth", (unfinished.clone(),))?;
            query = lf.call_method1("select", (nth,))?;
        }
        active = unfinished;
    }

    accs.iter().map(|a| a.finish(sel).map_err(PyErr::from)).collect()
}

/// Phase two, `reduce`'s shape: select per column, each `Sample` variant down its own route,
/// with the GIL released for all four.
///
/// A wrong dtype or a `raise` policy meeting a missing value fails the call; nothing here is
/// a per-column failure, because a selection - unlike a sum - cannot overflow.
pub fn order_select(py: Python<'_>, sample: &Sample, sel: &Select) -> PyResult<Vec<Vec<f64>>> {
    match sample {
        Sample::Column(s) => {
            // A flagged column is read in O(log n) and a short one in less time than entering
            // the pool takes (~8 us). Neither path touches rayon (see `INLINE_MAX_ROWS`), so
            // both run here, on the calling thread; the answer is the one the pool would give.
            if let Some(out) = series_sorted_select(s, sel).map_err(polars_value_err)? {
                return Ok(vec![out?]);
            }
            if inline(s.len()) {
                return Ok(vec![series_select(s, sel).map_err(polars_value_err)??]);
            }
            Ok(vec![
                py.detach(|| in_pool(|| series_select(s, sel)))
                    .map_err(polars_value_err)?
                    .map_err(PyErr::from)?,
            ])
        }
        Sample::Pairs(p) if inline(p.len()) => Ok(vec![pairs_select(p, sel)?]),
        Sample::Pairs(p) => Ok(vec![
            py.detach(|| in_pool(|| pairs_select(p, sel))).map_err(PyErr::from)?
        ]),
        Sample::Frame(df) => {
            let per: Vec<PMFResult<Vec<f64>>> = py
                .detach(|| -> PolarsResult<Vec<PMFResult<Vec<f64>>>> {
                    in_pool(|| {
                        df.columns()
                            .par_iter()
                            .map(|c: &Column| series_select(c.as_materialized_series(), sel))
                            .collect()
                    })
                })
                .map_err(polars_value_err)?;
            per.into_iter().map(|r| r.map_err(PyErr::from)).collect()
        }
        Sample::Lazy(obj) => lazy_select(py, obj.bind(py), sel),
    }
}


