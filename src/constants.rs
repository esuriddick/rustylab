// The coefficients keep every digit of their published sources, so they can
// be checked against them; the compiler rounds them.
#![allow(clippy::excessive_precision)]

// ---------------------------------------------------------------------------
// Random variates
// ---------------------------------------------------------------------------

/// Chunk size for rayon in rvs functions of `stats`
/// **Part of the seeding contract, not a tuning knob.** Each chunk seeds its own RNG
/// stream from its chunk index (`splitmix64(base_seed + chunk_idx)`), so changing this
/// value changes every number `rvs` returns for a given `random_state`. It must stay
/// fixed, and it must not be derived from the thread count, or seeded draws would stop
/// being reproducible across machines.
pub const CHUNK_SIZE: usize = 2048;

// ---------------------------------------------------------------------------
// Streaming sums and frames (`misc::fsum`, `stats::descriptive::moments`, `utils`)
// ---------------------------------------------------------------------------

/// Values per morsel requested from `LazyFrame.collect_batches`, across all columns: the
/// row count asked for is this divided by the frame's width, so one batch holds about
/// 8 MiB of `f64` - more only for a frame wider than `FSUM_BATCH_VALUES / FSUM_BATCH_MIN_ROWS`
/// columns (1,024 today), where the row floor takes over.
pub const FSUM_BATCH_VALUES: usize = 1 << 20;

/// Fewest rows per morsel, whatever the width: below this, the per-batch cost of crossing
/// from Python into Rust outweighs the fold itself.
pub const FSUM_BATCH_MIN_ROWS: usize = 1 << 10;

/// Below this many rows an exact fold goes straight into `FsumState`: allocating, clearing
/// and scanning the two 2048-bucket tables of `ExpBuckets` costs more than the buckets save.
/// The descriptive reductions and `misc::fsum`'s float path both use it. Below it `fsum`
/// sums value by value, as `math.fsum` does, so its overflow behaviour changes here too.
/// The setup costs ~1-2 us a call. Per group on one thread, a variance repays it by 128 rows
/// (7.8 -> 6.8 us, and 36 -> 14 us at 1,000), a t-test with an inexact shift too
/// (25 -> 17 us), while a plain sum or an exactly-subtracted shift breaks even near 200-250
/// rows, ~0.5-1 us behind at 128.
pub const FSUM_BUCKET_MIN_ROWS: usize = 1 << 7;

// `lazy_reduce` in `stats::descriptive::moments` relies on its batch floor keeping every
// slice on the bucketed path.
const _: () = assert!(FSUM_BATCH_MIN_ROWS >= FSUM_BUCKET_MIN_ROWS);

/// Up to this many rows an eager column is reduced on the calling thread, without releasing the
/// GIL or entering the crate pool. Entering the pool costs ~8 us a call, which on a short column
/// is most of the work. It is `misc::fsum::fsum_grain`'s floor, so no fold or scan below it
/// splits across threads, and `stats::descriptive::order`'s rayon split needs twice
/// `ORDER_PAR_MIN_ROWS`: nothing on this path touches rayon, which outside the crate pool would
/// stand up rayon's global pool instead.
pub const INLINE_MAX_ROWS: usize = 1 << 14;

/// Fewest columns for which `utils::one_row_frame` builds its frame as one Series turned on
/// its side by Polars: that costs two Python calls (~70 us) whatever the width, against
/// ~2.7 us a column for a frame handed over column by column.
pub const ONE_ROW_TRANSPOSE_MIN_COLS: usize = 32;

// ---------------------------------------------------------------------------
// Hypothesis testing (`stats::hypothesis_testing`)
// ---------------------------------------------------------------------------

/// Fewest columns `ttest_1samp` tests in parallel. Entering the pool costs ~20 us a call,
/// against a few microseconds a column to finish a test with its confidence interval, so a
/// narrow frame stays on the calling thread.
pub const TTEST_PAR_MIN_COLS: usize = 32;

// ---------------------------------------------------------------------------
// Order statistics (`stats::descriptive::order`)
// ---------------------------------------------------------------------------

/// Bits of the sort key one narrowing pass of `stats::descriptive::order` fixes.
///
/// 16 bits is 65 536 `u64` counters - 512 KiB - per column, and divides both 64 and 128, so a
/// key is pinned in 4 passes (`f64` and the 64-bit integers) or 8 (the 128-bit ones).
pub const ORDER_DIGIT_BITS: u32 = 16;

/// The digit width a frame too wide for `ORDER_DIGIT_BITS` falls back to: 256 counters -
/// 2 KiB - per column, at the price of twice the passes.
pub const ORDER_DIGIT_BITS_WIDE: u32 = 8;

/// The counter budget that chooses between the two digit widths above: 1 Mi `u64`, 8 MiB in
/// all, the same order of magnitude `FSUM_BATCH_VALUES` allows one streamed batch. Read off
/// the frame's width alone, so the choice does not depend on how many threads ran.
pub const ORDER_HIST_MAX_SLOTS: usize = 1 << 20;

// Both digit widths have to divide both key widths, or a key would never be pinned exactly.
const _: () = assert!(64 % ORDER_DIGIT_BITS == 0 && 128 % ORDER_DIGIT_BITS == 0);
const _: () = assert!(64 % ORDER_DIGIT_BITS_WIDE == 0 && 128 % ORDER_DIGIT_BITS_WIDE == 0);
const _: () = assert!(ORDER_DIGIT_BITS_WIDE < ORDER_DIGIT_BITS);
const _: () = assert!(ORDER_HIST_MAX_SLOTS >= 1usize << ORDER_DIGIT_BITS);

/// How many values one narrowing pass may buffer instead of histogramming them, shared evenly
/// across the columns of a frame: 4 Mi `f64` is 32 MiB. A bucket past its column's share is
/// narrowed by another histogram pass, which re-reads the query, so this trades a few tens of
/// MiB for passes. It is not a limit on memory: a pass can hold one 512 KiB table per requested
/// level that is still being narrowed.
pub const ORDER_BUFFER_MAX_VALUES: u64 = 1 << 22;

/// The streamed batch `min` and `max` read a LazyFrame in, in values across all columns: 2 Mi
/// `f64` is 16 MiB. They keep no histogram and buffer nothing, so the batch is all the memory
/// they hold, and each batch costs a fixed ~40 us to hand over and fan out across the pool -
/// twice `FSUM_BATCH_VALUES` halves that. Still half of `ORDER_BUFFER_MAX_VALUES`, so neither
/// raises the bound on what a selection over a LazyFrame can hold.
pub const ORDER_EXTREME_BATCH_VALUES: usize = 1 << 21;
const _: () = assert!(ORDER_EXTREME_BATCH_VALUES as u64 <= ORDER_BUFFER_MAX_VALUES);
/// From this height on, an eager `DataFrame` has its sorted flags read back from Python
/// (`order::restore_sorted`). Reading them costs about 1 µs per column, which on a column
/// shorter than this is a real share of selecting from it.
pub const ORDER_FLAG_MIN_ROWS: usize = 1 << 16;

/// From this many rows on each side, `order::place_ranks` narrows the two sides of a partition
/// on separate threads. Below it, a rayon split costs more than it saves.
pub const ORDER_PAR_MIN_ROWS: usize = 1 << 14;

// A column short enough to be selected off the pool (`INLINE_MAX_ROWS`) must never reach
// `order::place_ranks`' rayon split, which needs `ORDER_PAR_MIN_ROWS` rows on each side.
const _: () = assert!(INLINE_MAX_ROWS < 2 * ORDER_PAR_MIN_ROWS);

/// Above this magnitude (2^1019) `order::blend` scales its endpoints down by
/// `BLEND_SCALE_DOWN` first: the running total holds up to three times the larger endpoint.
pub const BLEND_HUGE: f64 = 5.617791046444737e306;

/// 2^-4.
pub const BLEND_SCALE_DOWN: f64 = 0.0625;

/// Below this magnitude (2^-800) `order::blend` scales its endpoints up by `BLEND_SCALE_UP`
/// first, or the error term of `two_prod` would fall off the subnormal grid.
pub const BLEND_TINY: f64 = 1.499696813895631e-241;

/// 2^300.
pub const BLEND_SCALE_UP: f64 = 2.037035976334486e90;

// ---------------------------------------------------------------------------
// Quadrature (`integrate`)
// ---------------------------------------------------------------------------

/// Most partial results Wynn's epsilon table in `integrate` keeps. Older ones are dropped two
/// at a time, so the newest keeps its column parity; a table this deep has long since
/// extracted all the acceleration the sequence offers.
pub const QUAD_EPSILON_TABLE_LEN: usize = 50;

/// Largest `θ = ω·h` (frequency times half the subinterval) for which `quad`'s `cos`/`sin`
/// weights use Chebyshev moments. The moments cost `O(θ)` Bessel terms and lose about
/// `log10(θ)` digits to cancellation; past this, a subinterval goes to the Kronrod rule,
/// whose error estimate then forces it to be bisected until `θ` is small.
pub const QAWO_THETA_MAX: f64 = 1e5;

/// Fewest array elements for which the sampled-data integrators of `integrate` split their
/// lines across the crate pool. Entering the pool costs ~20 us a call (see
/// `TTEST_PAR_MIN_COLS`), so smaller arrays stay on the calling thread, where a rule's single
/// pass over them takes about as long.
pub const INTEGRATE_PAR_MIN_ELEMS: usize = 1 << 16;

/// Node values (subintervals × nodes × components) from which a `quad_vec` round with a
/// Gauss-Kronrod rule builds its subintervals on the crate pool. Below it, the pool's cost per
/// round outweighs the split; measured on 16 threads, rounds of 2^16-2^17 values ran up to
/// 1.07× slower on it, rounds of 2^18 broke even or gained 1.05×, and from 2^20 on the gain
/// was 1.1-1.4×. The split never changes the result, so this tunes speed only.
pub const QUAD_VEC_PAR_MIN_ELEMS: usize = 1 << 18;

/// `QUAD_VEC_PAR_MIN_ELEMS` for the trapezoid rule, whose rounds gain less from the pool:
/// measured on 16 threads, 0.85-0.88× up to 2^18 values, 0.99× at 2^19, 1.02× at 2^20 and
/// 1.15× at 2^21.
pub const QUAD_VEC_TRAPEZOID_PAR_MIN_ELEMS: usize = 1 << 20;

/// Components per block in which `quad_vec` splits its componentwise sums across the crate
/// pool. Each component is summed on its own, in the same order, so this tunes speed only,
/// never results: 2048 complex values are 32 KiB, so a block's 21 node slices and two sums
/// stay within L2.
pub const QUAD_VEC_PAR_BLOCK: usize = 1 << 11;

/// Bytes from which `integrate` copies a NumPy array straight out of its buffer rather than
/// through `tobytes`; below it, the extra attribute lookups cost more than the copy saved.
pub const INTEGRATE_DIRECT_READ_MIN_BYTES: usize = 1 << 16;

/// Order from which `integrate` finds the roots of its Gauss-Legendre rule on the crate pool.
/// Each root costs a few `O(n)` recurrence passes, so below this the whole rule takes less time
/// than entering the pool.
pub const GAUSS_PAR_MIN_N: usize = 256;

/// Half-width of the range of `t` that `tanhsinh` sums over: level 0 samples the integers of
/// `[-6, 6]`. At `t = 6` a node lies `2·exp(-π·sinh 6)`, about 2e-275, from its end of `[-1, 1]`:
/// still a normal double, so the node keeps its distance to the limit, and its weight, about
/// 1e-272, is negligible for any integrable singularity milder than `|x - a|^-0.99`.
pub const TANHSINH_T_MAX: i32 = 6;

/// Last level `tanhsinh` sums by default, after `12·2^10 + 1 = 12289` evaluations.
pub const TANHSINH_DEFAULT_MAXLEVEL: u32 = 10;

/// Largest `maxlevel` `tanhsinh` takes: its last level alone holds `12·2^23`, about 1e8, points
/// per integral, so a larger one could not be held in memory, let alone evaluated.
pub const TANHSINH_MAX_LEVEL: u32 = 24;

/// Points (unfinished integrals × nodes in the call) from which a `tanhsinh` call places its
/// nodes and sums its terms on the crate pool, one integral per task. Each integral is still
/// summed in order on one thread, so the split never changes the result.
pub const TANHSINH_PAR_MIN_POINTS: usize = 1 << 15;

/// Nodes from which `tanhsinh` builds a level of its rule on the crate pool.
pub const TANHSINH_PAR_MIN_NODES: usize = 1 << 13;

/// Terms `nsum` adds one by one by default: a sum with more terms adds only its first ones, and
/// takes the rest from the integral of `f` over them.
pub const NSUM_DEFAULT_MAXTERMS: usize = 1 << 20;

/// Largest `maxterms` `nsum` takes: a sum of up to `maxterms` terms is evaluated in one call to
/// `f`, which holds its points, the array `f` returns and their copies at once: under 1 GiB per
/// sum at this size.
pub const NSUM_MAX_MAXTERMS: usize = 1 << 24;

/// Level from which `nsum` tests the tanh-sinh integral of a tail for convergence: the first
/// call sums levels 0 to 2, the fewest the error estimate needs.
pub const NSUM_MINLEVEL: u32 = 2;

/// Last level `nsum` sums the integral of a tail to, as `tanhsinh` does by default. A tail that
/// still has not converged is most likely that of a divergent sum.
pub const NSUM_MAXLEVEL: u32 = TANHSINH_DEFAULT_MAXLEVEL;

/// Terms `nsum` adds per chunk of a compensated sum. Chunks are fixed, and their sums added in
/// order, so a sum is the same on the crate pool as off it.
pub const NSUM_CHUNK: usize = 1 << 16;

/// Points per call to `f` from which `nsum` works on the crate pool.
pub const NSUM_PAR_MIN_POINTS: usize = 1 << 15;

/// Most points `cubature` lets one region's rule take: `21^5`, about 4.1e6, fits, so `gk21` and
/// `gk15` run in up to 5 dimensions, and `genz-malik` (`2^n + 2n² + 2n + 1` points) in up to 21.
pub const CUBATURE_MAX_RULE_POINTS: usize = 1 << 22;

/// Most values (points × components) one call to `f` receives from `cubature`: a round that
/// holds more, as a split region of a product rule does with `2^n` times its rule's points, takes
/// several calls, whole regions to each, so that its memory stays within some hundreds of MB. A
/// single region of more values still goes in one call. The `cubature` docstring quotes this
/// value, so change it there too.
pub const CUBATURE_MAX_CALL_VALUES: usize = 1 << 22;

/// Coordinates (points × dimensions), or values (points × components), from which a `cubature`
/// round places its points, or builds its regions, on the crate pool. Each point is placed, and
/// each component summed, in the same order either way, so the split never changes the result.
/// Not measured on its own: this is `QUAD_VEC_PAR_MIN_ELEMS`, whose rounds do the same work per
/// value.
pub const CUBATURE_PAR_MIN_ELEMS: usize = QUAD_VEC_PAR_MIN_ELEMS;

/// Points per task when a `cubature` round places its points on the crate pool, and components
/// per task when it builds a region's sums there, so that a round of one large region still shares
/// out the placing of its points, and its sums once it has more components than a block. Tunes
/// speed only, never results. Not measured on its own: this is
/// `QUAD_VEC_PAR_BLOCK`, whose blocks do the same work per component.
pub const CUBATURE_PAR_BLOCK: usize = QUAD_VEC_PAR_BLOCK;

// ---------------------------------------------------------------------------
// ODE and BVP solvers (`integrate::ode`, `integrate::bvp`)
// ---------------------------------------------------------------------------

/// Order above which the ODE solvers' LU factorization runs on the crate pool: it enters the
/// pool once, and each elimination step with more than this many rows below the pivot updates
/// them in parallel. The rows are independent, so the result is the same either way.
pub const ODE_LU_PAR_MIN_N: usize = 192;

/// Fewest rows one task of that parallel elimination step takes. Handing out rows one at a
/// time makes each step's fork-join and the rows' moves between cores cost more than the
/// update itself until the order is well above `ODE_LU_PAR_MIN_N`.
pub const ODE_LU_PAR_MIN_ROWS: usize = 16;

/// Stored Jacobian entries (`n²` when dense) from which Radau factors its real and complex
/// iteration matrices side by side on the crate pool. Each factorization is independent and
/// made exactly as it would be alone; below this, one costs less than the fork-join.
pub const ODE_FACTOR_PAR_MIN_NNZ: usize = 1 << 12;

/// Stored Jacobian entries from which Radau's Newton iterations solve with the real and the
/// complex factorizations side by side on the crate pool. A solve costs about as much as its
/// factors hold, far less than a factorization, so the bar is higher.
pub const ODE_SOLVE_PAR_MIN_NNZ: usize = 1 << 15;

/// Components from which the explicit Runge-Kutta methods form their combinations of stages
/// on the crate pool; each component is computed exactly as in the serial loop.
pub const ODE_VEC_PAR_MIN_N: usize = 1 << 15;

/// Components per chunk of those combinations: small enough that a chunk of the result stays
/// in L1 while every stage streams past it.
pub const ODE_VEC_CHUNK: usize = 1 << 10;

/// Values (times × components) from which `OdeSolution` and the dense outputs of the ODE
/// solvers evaluate their interpolants on the crate pool; each value is an independent
/// polynomial evaluation of a few dozen flops.
pub const ODE_DENSE_PAR_MIN_ELEMS: usize = 1 << 15;

/// Work (intervals × `n² · (n + k)`, the flops of one interval's blocks) from which `solve_bvp`
/// forms the blocks of its collocation Jacobian on the crate pool. Each interval's blocks are
/// two small matrix products, independent of every other interval's, so the result is the
/// same either way.
pub const BVP_PAR_MIN_WORK: usize = 1 << 16;

// ---------------------------------------------------------------------------
// Root finding and optimization (`optimize`)
// ---------------------------------------------------------------------------

/// From this many elements on, an array `newton` from real starts advances them
/// on the crate pool between callbacks. Below it, a rayon split costs more than
/// it saves: a real step takes only a few nanoseconds.
pub const ROOT_PAR_MIN_ELEMS: usize = 1 << 17;

/// `ROOT_PAR_MIN_ELEMS` for complex starts, whose steps cost several times more.
pub const ROOT_PAR_MIN_ELEMS_COMPLEX: usize = 1 << 13;

/// From this many bytes on, the arrays an elementwise `newton` or `fixed_point`
/// hands to its callbacks, and reads back from them, are copied on the crate
/// pool. Below it, waking the pool costs more than the copy saves: 16 KB copy
/// in 0.1 µs, while a pool job takes 7–15 µs.
pub const ROOT_COPY_PAR_MIN_BYTES: usize = 1 << 22;

/// Largest dense `n×n` matrix `crate::optimize` will allocate for one inverse
/// Hessian: 64 Mi f64, i.e. 512 MiB, which is reached at n = 8_192. Past that
/// the dense quasi-Newton methods refuse to start and say which method to use
/// instead, rather than asking the allocator for a matrix that cannot fit:
/// a parameter vector of n = 100_000 would need 80 GB.
pub const OPTIMIZE_MAX_DENSE_ELEMS: usize = 1 << 26;

/// Smallest `rtol` the bracketing root finders accept: `4·ε`. Their stopping
/// test is `|step| < xtol + rtol·|x|`, and a relative tolerance below a few
/// ulps asks for a bracket narrower than floating point can represent around
/// `x`, so the run would only spend its iteration budget.
pub const ROOT_RTOL_MIN: f64 = 4.0 * f64::EPSILON;

/// Default absolute tolerance of the bracketing root finders.
pub const ROOT_XTOL: f64 = 2e-12;

/// Default absolute tolerance of `newton`, which also serves the secant and
/// Halley methods.
pub const NEWTON_TOL: f64 = 1e-12;

/// Default iteration budget of every scalar root finder.
pub const ROOT_MAXITER: usize = 100;

// ---------------------------------------------------------------------------
// Double-double logarithm (`utils::dd_ln` and friends)
// ---------------------------------------------------------------------------

/// The low limb of ln(2): `core::f64::consts::LN_2 + LN_2_LO` carries ln(2) to ~106 bits.
pub const LN_2_LO: f64 = 2.3190468138462996e-17;

/// The low limb of ln(2π): `LN_2PI + LN_2PI_LO` carries ln(2π) to ~106 bits, the same
/// convention as `LN_2_LO`.
pub const LN_2PI_LO: f64 = -7.756588316134483e-17;

/// ln(1 + j/64) as double-double pairs, for j = -19 ..= 27. That is exactly the range the
/// mantissa reaches after `dd_ln`'s power-of-two reduction puts it in [1/sqrt(2), sqrt(2)):
/// (1/sqrt(2) - 1)*64 = -18.75 and (sqrt(2) - 1)*64 = 26.51.
///
/// Snapping to the nearest node before the atanh series cuts |w| from 0.1716 to 0.0056,
/// so the series needs 8 fixed terms instead of ~16 iterated ones and the per-term
/// `dd_div` disappears. Measured against 60-digit mpmath over 300k random inputs, the
/// table-driven form is accurate to 2.63e-32 relative where the single-stage form managed
/// 3.20e-32 - it is faster and slightly closer to the double-double floor.
///
/// Generated with mpmath at 60 digits: hi = float(v), lo = float(v - mpf(hi)).
pub const LN_1P_J64_OFFSET: i32 = 19;
pub const LN_1P_J64: [(f64, f64); 47] = [
    (-0.3522205935893521,    -5.7233316949182485e-18),  // j = -19
    (-0.33024168687057687,    1.0828321637483858e-17),  // j = -18
    (-0.3087354816496133,     1.6199186085148102e-17),  // j = -17
    (-0.2876820724517809,    -2.607160616442564e-17),   // j = -16
    (-0.26706278524904525,    7.32891532732017e-18),    // j = -15
    (-0.24686007793152578,   -1.361743371748368e-17),   // j = -14
    (-0.22705745063534608,   -9.551415762738488e-18),   // j = -13
    (-0.2076393647782445,    -1.2053243216686129e-17),  // j = -12
    (-0.18859116980755003,    7.432164219196925e-18),   // j = -11
    (-0.16989903679539747,    4.868008764439071e-19),   // j = -10
    (-0.15154989812720093,   -5.1669593684615594e-18),  // j =  -9
    (-0.13353139262452263,    3.664457663660085e-18),   // j =  -8
    (-0.1158318155251217,    -4.338484369808096e-18),   // j =  -7
    (-0.09844007281325252,    4.439009633675136e-18),   // j =  -6
    (-0.0813456394539524,    -5.07707635593117e-18),    // j =  -5
    (-0.06453852113757118,    6.470486661692933e-18),   // j =  -4
    (-0.048009219186360606,  -1.4390903347292205e-18),  // j =  -3
    (-0.0317486983145803,    -3.0382263084680858e-18),  // j =  -2
    (-0.015748356968139168,  -1.0021578630528974e-18),  // j =  -1
    ( 0.0,                    0.0),                     // j =   0
    ( 0.015504186535965254,  -3.278321022892429e-19),   // j =   1
    ( 0.030771658666753687,   1.0431732029005968e-18),  // j =   2
    ( 0.0458095360312942,     1.902959866474257e-18),   // j =   3
    ( 0.06062462181643484,    2.6424025938726934e-18),  // j =   4
    ( 0.07522342123758753,   -5.930604196293241e-18),   // j =   5
    ( 0.08961215868968714,   -5.4268129336647135e-18),  // j =   6
    ( 0.10379679368164356,    5.47772415726659e-18),    // j =   7
    ( 0.11778303565638346,   -1.1971685747593677e-18),  // j =   8
    ( 0.13157635778871926,    1.1123000879729588e-17),  // j =   9
    ( 0.1451820098444979,     8.242418783022475e-18),   // j =  10
    ( 0.15860503017663857,    1.1257003872182592e-17),  // j =  11
    ( 0.17185025692665923,   -6.0224538210113705e-18),  // j =  12
    ( 0.184922338494012,      3.0236614153574064e-18),  // j =  13
    ( 0.19782574332991987,    1.2821194372980142e-17),  // j =  14
    ( 0.21056476910734964,   -4.249405314729895e-18),   // j =  15
    ( 0.22314355131420976,   -9.091270597324799e-18),   // j =  16
    ( 0.2355660713127669,    -2.3943371495187355e-18),  // j =  17
    ( 0.24783616390458127,   -1.2432209578702523e-17),  // j =  18
    ( 0.25995752443692605,    2.069806938978935e-17),   // j =  19
    ( 0.27193371548364176,    7.83319637697442e-19),    // j =  20
    ( 0.2837681731306446,    -2.032665581126656e-17),   // j =  21
    ( 0.2954642128938359,    -2.16461086040599e-17),    // j =  22
    ( 0.3070250352949119,    -1.2319916200101964e-17),  // j =  23
    ( 0.3184537311185346,     2.7114779367326236e-17),  // j =  24
    ( 0.329753286372468,      2.122020616196946e-18),   // j =  25
    ( 0.3409265869705932,     1.7467136443544747e-17),  // j =  26
    ( 0.3519764231571782,    -1.2953893030191963e-17),  // j =  27
];

/// Odd reciprocals 1/(2k+1) for the second-stage atanh series, as double-double pairs.
/// After the node reduction |w| <= 0.0056, so w^2 <= 3.1e-5 and term 7 is worth
/// 3.1e-5^7 ~= 2.7e-32 relative - already at the double-double floor, which is why the
/// count is fixed at 8 and there is no convergence test.
///
/// The first four coefficients have to carry their second limb: term k contributes at
/// relative weight w^(2k), so a coefficient rounded to a single f64 (~1e-17) shows up at
/// 1e-17*w^(2k), which only falls under 1e-32 from k = 4 onward. The remaining entries
/// carry theirs anyway - it costs nothing.
pub const ATANH_COEFF_8: [(f64, f64); 8] = [
    (1.0,                 0.0),                     // 1/1
    (0.3333333333333333,  1.850371707708594e-17),   // 1/3
    (0.2,                -1.1102230246251566e-17),  // 1/5
    (0.14285714285714285, 7.93016446160826e-18),    // 1/7
    (0.1111111111111111,  6.1679056923619804e-18),  // 1/9
    (0.09090909090909091,-2.523234146875356e-18),   // 1/11
    (0.07692307692307693,-4.270088556250602e-18),   // 1/13
    (0.06666666666666667, 9.251858538542971e-19),   // 1/15
];

/// Odd reciprocals 1/(2k+1) of the atanh series, as double-double pairs. Only the leading
/// terms need the second word: term k carries a factor r^(2k) ≤ 0.0295^k, so from k = 6 the
/// f64 coefficient is already below the double-double floor.
pub const ATANH_COEFF: [(f64, f64); 6] = [
    (1.0,                 0.0),                      // 1/1
    (0.3333333333333333,  1.850371707708594e-17),    // 1/3
    (0.2,                -1.1102230246251566e-17),   // 1/5
    (0.14285714285714285, 7.93016446160826e-18),     // 1/7
    (0.1111111111111111,  6.1679056923619804e-18),   // 1/9
    (0.09090909090909091, -2.523234146875356e-18),   // 1/11
];

/// Number of atanh series terms: |r| ≤ 0.1716, so r² ≤ 0.0295 and 0.0295^20 ≈ 1e-31.
pub const ATANH_TERMS: usize = 20;

// ---------------------------------------------------------------------------
// Incomplete gamma, Temme's uniform asymptotic expansion (`utils`)
// ---------------------------------------------------------------------------

/// Taylor coefficients of Temme's uniform asymptotic expansion (DLMF 8.12.7):
/// `c_k(eta) = sum_n TEMME_D[k][n] * eta^n`, used by `utils::igam_asymptotic_series`
/// near `x = s`, where the series and the continued fraction both need O(sqrt(s)) terms.
///
/// Derived, not transcribed. Substituting `t = s*u` then `u - ln u = 1 + w^2/2` turns the
/// incomplete-gamma integral into a Gaussian one with amplitude `g(w) = w/(u(w) - 1)`;
/// splitting `f(w) = f(0) + w*[(f(w) - f(0))/w]` and integrating the second piece by parts
/// yields `A_k = f_k(0)` against the erfc term and `u_k(eta)` against the Gaussian, and
/// `sum_k c_k/s^k = (sum_k u_k/s^k)/(sum_k A_k/s^k)`. The `A_k` fall out as exactly the
/// Stirling series of Gamma*(s) (1, 1/12, 1/288, -139/51840), which is the check that the
/// decomposition is right; `c_0(0) = -1/3` and `c_1(0) = -1/540` are the published values,
/// and row 0 below is the published `c_0(eta) = -1/3 + eta/12 - 2*eta^2/135 + eta^3/864`.
///
/// Sized 25x25 because that is where truncation stops mattering: against 50-digit mpmath
/// over the whole branch region, the full 26x42 derivation and this 25x25 slice both give
/// 5.7e-48 in exact arithmetic, and rounding the slice to f64 gives 2.7e-19 - two orders
/// below anything the f64 evaluation can hold onto.
pub const TEMME_D: [[f64; 25]; 25] = [
    [ // c_0
        -0.3333333333333333, 0.08333333333333333, -0.014814814814814815, 0.0011574074074074073, 0.0003527336860670194,
        -0.0001787551440329218, 3.919263178522438e-05, -2.185448510679992e-06, -1.85406221071516e-06, 8.296711340953087e-07,
        -1.7665952736826078e-07, 6.707853543401498e-09, 1.0261809784240309e-08, -4.382036018453353e-09, 9.14769958223679e-10,
        -2.5514193994946248e-11, -5.830772132550426e-11, 2.4361948020667415e-11, -5.0276692801141755e-12, 1.1004392031956135e-13,
        3.371763262400985e-13, -1.392388722418162e-13, 2.8534893807047445e-14, -5.139111834242572e-16, -1.9752288294349442e-15,
    ],
    [ // c_1
        -0.001851851851851852, -0.003472222222222222, 0.0026455026455026454, -0.0009902263374485596, 0.00020576131687242798,
        -4.018775720164609e-07, -1.8098550334489977e-05, 7.64916091608111e-06, -1.6120900894563446e-06, 4.647127802807434e-09,
        1.378633446915721e-07, -5.752545603517705e-08, 1.1951628599778148e-08, -1.7543241719747647e-11, -1.0091543710600413e-09,
        4.162792991842583e-10, -8.56390702649298e-11, 6.067215101604758e-14, 7.1624989648114856e-12, -2.933186643771437e-12,
        5.996696365683689e-13, -2.1671786527323313e-16, -4.978339972369262e-14, 2.0291628823713425e-14, -4.13125571381061e-15,
    ],
    [ // c_2
        0.004133597883597883, -0.0026813271604938273, 0.0007716049382716049, 2.0093878600823047e-06, -0.0001073665322636516,
        5.2923448829120125e-05, -1.2760635188618728e-05, 3.423578734096138e-08, 1.3721957309062934e-06, -6.298992138380055e-07,
        1.4280614206064242e-07, -2.0477098421990866e-10, -1.409252991086752e-08, 6.228974084922022e-09, -1.3670488396617114e-09,
        9.428356159014678e-13, 1.2872252400089318e-10, -5.5645956134363323e-11, 1.197593554636698e-11, -4.1689782251838634e-15,
        -1.0940640427884595e-12, 4.662239946390136e-13, -9.905105763906907e-14, 1.8931876768373515e-17, 8.859221872591127e-15,
    ],
    [ // c_3
        0.0006494341563786008, 0.00022947209362139917, -0.0004691894943952557, 0.00026772063206283885, -7.561801671883977e-05,
        -2.396505113867297e-07, 1.1082654115347302e-05, -5.6749528269915965e-06, 1.4230900732435883e-06, -2.7861080291528143e-11,
        -1.6958404091930278e-07, 8.099464905388083e-08, -1.9111168485973655e-08, 2.3928620439808118e-12, 2.0620131815488797e-09,
        -9.460496661855133e-10, 2.1541049775774907e-10, -1.388823336813903e-14, -2.1894761681963938e-11, 9.790998951171684e-12,
        -2.178219188018096e-12, 6.208819573407901e-17, 2.126978363279737e-13, -9.344688791517433e-14, 2.045367122678285e-14,
    ],
    [ // c_4
        -0.0008618882909167117, 0.0007840392217200666, -0.0002990724803031902, -1.4638452578843418e-06, 6.641498215465122e-05,
        -3.968365047179435e-05, 1.1375726970678419e-05, 2.507497226237533e-10, -1.6954149536558305e-06, 8.907507532205309e-07,
        -2.292934834000805e-07, 2.956794137544049e-11, 2.8865829742708783e-08, -1.4189739437803219e-08, 3.4463580499464896e-09,
        -2.3024517174528067e-13, -3.9409233028046403e-10, 1.86023389685045e-10, -4.356323005056618e-11, 1.278600101629623e-15,
        4.67927502665792e-12, -2.149246470613483e-12, 4.908815614809652e-13, -6.33859148489156e-18, -5.045332069080094e-14,
    ],
    [ // c_5
        -0.00033679855336635813, -6.972813758365857e-05, 0.0002772753244959392, -0.00019932570516188847, 6.797780477937208e-05,
        1.419062920643967e-07, -1.3594048189768693e-05, 8.018470256334202e-06, -2.291481176508095e-06, -3.252473551298454e-10,
        3.4652846491085265e-07, -1.8447187191171344e-07, 4.8240967037894184e-08, -1.7989466721743514e-14, -6.306194500013523e-09,
        3.162417628774568e-09, -7.840924253697429e-10, 5.192679165254041e-15, 9.358944242306784e-11, -4.513426216163278e-11,
        1.0799129993116828e-11, -3.661886712685252e-17, -1.210902069055155e-12, 5.680743584990564e-13, -1.3249659916340829e-13,
    ],
    [ // c_6
        0.0005313079364639922, -0.0005921664373536939, 0.0002708782096718045, 7.902353232660328e-07, -8.153969367561969e-05,
        5.61168275310625e-05, -1.8329116582843375e-05, -3.0796134506033047e-09, 3.465155368803609e-06, -2.0291327396058603e-06,
        5.788792863149004e-07, 2.338630673826657e-13, -8.828600746330484e-08, 4.7435958880408125e-08, -1.2545415020710383e-08,
        8.649648858010293e-14, 1.6846058979264062e-09, -8.575492823577594e-10, 2.1598224929232125e-10, -7.613230520476153e-16,
        -2.6639822008536144e-11, 1.3065700536611057e-11, -3.1799163902367977e-12, 4.710976121367431e-18, 3.6902800842763465e-13,
    ],
    [ // c_7
        0.00034436760689237765, 5.171790908260592e-05, -0.00033493161081142234, 0.0002812695154763237, -0.00010976582244684731,
        -1.2741009095484485e-07, 2.7744451511563645e-05, -1.8263488805711332e-05, 5.7876949497350525e-06, 4.93875893393627e-10,
        -1.0595367014026043e-06, 6.166714376110408e-07, -1.7562973359060463e-07, -1.297447328701544e-12, 2.695423606288966e-08,
        -1.4578352908731272e-08, 3.887645959386175e-09, -3.881002251019412e-17, -5.327994173877286e-10, 2.7437977643314844e-10,
        -6.995796092070568e-11, 2.589986387486848e-17, 8.856689099669639e-12, -4.403168815871311e-12, 1.0865561947091654e-12,
    ],
    [ // c_8
        -0.0006526239185953094, 0.0008394987206720873, -0.000438297098541721, -6.969091458420552e-07, 0.00016644846642067547,
        -0.00012783517679769218, 4.629953263691304e-05, 4.557909867922708e-09, -1.0595271125805195e-05, 6.783342904865167e-06,
        -2.1075476666258803e-06, -1.7213731432817144e-11, 3.773587741611098e-07, -2.1867506700122867e-07, 6.220228804018927e-08,
        6.597703826733e-16, -9.590386497425686e-09, 5.213214492280807e-09, -1.3991589583935709e-09, 5.382058999060575e-16,
        1.9484714275467745e-10, -1.0127287556389682e-10, 2.6077347197254926e-11, -5.090418699993299e-18, -3.4502400832843294e-12,
    ],
    [ // c_9
        -0.0005967612901927463, -7.204895416020011e-05, 0.0006782308837667328, -0.0006401475260262758, 0.00027750107634328704,
        1.819700838046515e-07, -8.479507117068503e-05, 6.105192082501531e-05, -2.1073920183404862e-05, -8.858589014125599e-10,
        4.5284535953805374e-06, -2.8427815022504407e-06, 8.708234177864641e-07, 3.6886101871706966e-12, -1.534469519070206e-07,
        8.862466778790695e-08, -2.5184812301826817e-08, -1.0225912098215092e-14, 3.896947075815478e-09, -2.1267304792235634e-09,
        5.737013552805138e-10, -1.8877498501697116e-19, -8.280578595383075e-11, 1.5427587582647577e-14, 2.847511447872788e-13,
    ],
    [ // c_10
        0.0013324454494800656, -0.0019144384985654776, 0.0011089369134596636, 9.9324041226423e-07, -0.0005087450129309319,
        0.00042735056665392886, -0.00016858853767910798, -8.1301893922785e-09, 4.5284402370562144e-05, -3.127053674781734e-05,
        1.044986828530338e-05, 4.8435226265680926e-11, -2.148256587345626e-06, 1.329369701097492e-06, -4.029569309210103e-07,
        -1.756787766632329e-13, 7.014504316366825e-08, -4.040787734999483e-08, 1.1474026743371964e-08, 3.964274685356394e-18,
        -1.8217272666910748e-09, 3.5482448238577084e-13, 6.834029530803947e-12, -1.3609674717881217e-14, -8.627586308763805e-15,
    ],
    [ // c_11
        0.001579727660730835, 0.00016251626278391583, -0.0020633421035543276, 0.00213896861856891, -0.0010108559391263003,
        -3.99127055299192e-07, 0.0003623502508476469, -0.00028143901463712157, 0.00010449513336495887, 2.12114184918303e-09,
        -2.5779417251947842e-05, 1.7281818956040464e-05, -5.641377387290428e-06, -1.1024320105776174e-11, 1.1223224418895174e-06,
        -6.869339637952674e-07, 2.0653236975414888e-07, 4.6714772409838506e-14, -3.6434554958985125e-08, 7.45152480241878e-12,
        1.5034929518102658e-10, -3.132890827687846e-13, -2.0700744311107463e-13, 2.324070451203823e-17, -9.591475588071921e-15,
    ],
    [ // c_12
        -0.004072512119514016, 0.00640336283380807, -0.004041016108167662, -2.1837328028662328e-06, 0.002174044180125464,
        -0.001970044051841889, 0.0008359546974796246, 1.9445447567109655e-08, -0.000257793871204217, 0.00019009987368139304,
        -6.769649993743896e-05, -1.4440629666426571e-10, 1.5712512518742267e-05, -1.0304008744776894e-05, 3.304517767401387e-06,
        7.982976024232571e-13, -6.558219797857793e-07, 1.4157501203321038e-10, 3.0069867206985537e-09, -6.5790886220711485e-12,
        -4.554218545080081e-12, 5.571647849278664e-16, -2.3020005149802656e-13, 3.992546030657186e-15, -1.8371916629432886e-16,
    ],
    [ // c_13
        -0.0059475779383993, -0.0005401647678926045, 0.00879104135507679, -0.009857631558785612, 0.005013469503102154,
        1.2807521786221875e-06, -0.0020626019342754685, 0.0017109128573523059, -0.000676953127141338, -6.901154567656214e-09,
        0.00018855128143995903, -0.0001339521566349197, 4.626318303352804e-05, 4.003423061332135e-11, -1.0493157534176421e-05,
        2.4069385812061384e-09, 5.4126134338069624e-08, -1.2515868221186653e-10, -9.105217691099267e-11, 1.0995809334024378e-14,
        -5.06656019531247e-12, 9.272015572464987e-14, -4.5919792695346e-15, -1.597070081345955e-17, 3.0016752674438047e-15,
    ],
    [ // c_14
        0.01740202778752271, -0.02952788094569912, 0.020045875571402798, 7.0289515966903405e-06, -0.012375421071343148,
        0.011976293444235255, -0.0054156038466518525, -6.329089339641862e-08, 0.0018855118129005065, -0.001473473274825001,
        0.0005551581009770838, 5.240683441255066e-10, -0.0001469041999354018, 3.610171169662327e-08, 8.660186435356162e-07,
        -2.127711379470408e-09, -1.6389706801746241e-09, 2.2207984334445868e-13, -1.0133391967605913e-10, 1.947182712066325e-12,
        -1.0084141315775883e-13, -4.4253805181569826e-16, 7.205561996294144e-14, -3.420546414578537e-15, 5.856146269913367e-16,
    ],
    [ // c_15
        0.03024912416090589, 0.0024817436002649977, -0.049939134373457025, 0.05991564300930787, -0.03248320760162339,
        -5.721296865210344e-06, 0.015085251778569354, -0.013261324005088445, 0.0055515262632426145, 3.026318225703001e-08,
        -0.0017628556156063133, 4.6952032075693324e-07, 1.2124564018996222e-05, -3.204506292990878e-08, -2.6196519664374857e-08,
        3.0219772541475535e-12, -1.825732257622579e-09, 3.771582823001975e-11, -2.165284683092737e-12, -6.043935310135656e-15,
        1.5951797416036375e-12, -8.278399637787611e-14, 1.4897325994924744e-14, -4.707924470904524e-18, -2.568269654124662e-15,
    ],
    [ // c_16
        -0.09905102088015905, 0.17954011706123485, -0.12989606383463778, -3.1478872752284355e-05, 0.09051063527684813,
        -0.0928288244111844, 0.04441211283987781, 2.7779236316835886e-07, -0.01762855155475611, 5.1626644972989e-06,
        0.00014549520665160613, -4.16602465261417e-07, -3.6677674248200716e-07, 5.620474865714062e-11, -2.9213986346450797e-08,
        6.412323995979986e-10, -3.883041948142366e-11, -1.7529487948285736e-13, 3.191607221813292e-11, -1.7387370247303993e-12,
        3.269043866985371e-13, 2.3727291726343893e-16, -6.170928798908177e-14, 6.00346291872121e-15, -1.2449557003696314e-15,
    ],
    [ // c_17
        -0.19994542198219728, -0.015056113040026424, 0.3647023946934849, -0.4643519231173355, 0.26640934719197895,
        3.403826602714719e-05, -0.14103544908774754, 4.685635615712889e-05, 0.001455284945062412, -4.731586370413386e-06,
        -4.369603437560406e-06, -4.73667077869096e-10, -4.108382153802338e-07, 1.0405237253689642e-08, -7.855246170863589e-10,
        1.60080842536713e-12, 5.849578750387475e-10, -3.7409950469347934e-11, 7.440756065067616e-12, -1.4774567073519026e-14,
        -1.4181410128432234e-12, 1.6307861055235784e-13, -3.500209498331836e-14, 8.344019753540698e-17, 4.546485727232061e-15,
    ],
    [ // c_18
        0.7243860850402943, -1.3918010932653375, 1.0654143352413967, 0.0001876173868950258, -0.8462073837282347,
        0.0003253031354448563, 0.011642869649193791, -4.261718169354043e-05, -4.372394934583183e-05, 7.281284524425832e-09,
        -4.93271839037646e-06, 1.3536907849917075e-07, -1.0842841671102252e-08, -4.196430325879405e-11, 9.373098880516595e-09,
        -6.363533025678279e-10, 1.3305572152783394e-10, 8.60794688775551e-14, -2.8438517413873736e-11, 3.4263076553032133e-12,
        -7.649695247507121e-13, -1.7727165672422178e-16, 1.0954528204031352e-13, -1.8504346744450084e-14, 4.0329686165506276e-15,
    ],
    [ // c_19
        1.6668949727276812, 0.1165462765994632, -3.4054488103687217, 0.003237396572207311, 0.07034815302506234,
        -0.0005471118767466065, -0.00029524324700003354, -2.976178065719684e-06, -5.1907669715619905e-05, 2.643797054975421e-06,
        -3.759890233801102e-07, 8.790461952805652e-09, 1.4550578240381894e-07, -1.5644222059728885e-08, 3.4020693723873465e-09,
        -3.4047332125031664e-11, -5.930460637363747e-10, 9.900683133999929e-11, -2.2296906095653703e-11, 1.4943654381676052e-13,
        2.8792785843710567e-12, -6.193927897335444e-13, 1.36506143194074e-13, -7.055553094648709e-16, -1.4807010304570184e-14,
    ],
    [ // c_20
        -6.772048861870956, -1.830601796526052e-36, 0.2831192236054266, -0.0028704509075750035, -0.0018125692797425162,
        3.9266693664638474e-39, -0.0004198291130296609, 2.4048879381398386e-05, -3.5438061865584806e-06, -1.8224488531480027e-41,
        1.766658398986419e-06, -2.0415666213093344e-07, 4.6432995491897706e-08, 9.62502353900718e-44, -9.595350052358011e-09,
        1.6860897170905352e-09, -3.9454876190428005e-10, -5.350657913652009e-46, 5.817152782199194e-11, -1.3020073793580085e-11,
        2.9638385048888587e-12, 3.057860919862478e-48, -3.586938829360569e-13, 9.00838816564091e-14, -1.9751585305588824e-14,
    ],
    [ // c_21
        0.5662384472108531, -0.008611352722725011, -0.007250277118970065, 2.1752098911631798e-38, -0.0025189746781779654,
        0.0001683421556697887, -2.8350449492467845e-05, -1.6802108275318623e-40, 1.766658398986419e-05, -2.245723283440268e-06,
        5.571959459027724e-07, 1.263532468818318e-42, -1.3433490073301215e-07, 2.529134575635803e-08, -6.312780190468481e-09,
        -9.142824782572478e-45, 1.047087500795855e-09, -2.4738140207802164e-10, 5.927677009777718e-11, 6.44165259153458e-47,
        -7.891265424593252e-12, 2.071929278097409e-12, -4.740380473341317e-13, -4.455836111253937e-49, 5.441474465224069e-14,
    ],
    [ // c_22
        -0.017371005145515133, 0.0007176127268937509, -0.010203474308604084, 0.0008516776217780233, -0.000167065182766897,
        -1.5393235962690027e-06, 0.00014167017349534796, -2.023032921894523e-05, 5.555993475361381e-06, 7.144590779557983e-09,
        -1.613540086298144e-06, 3.28845258525529e-07, -8.829055460293313e-08, -3.773525779858735e-11, 1.6761277419504098e-08,
        -4.205703547050294e-09, 1.0664797534051969e-09, 2.0978932741865955e-13, -1.5786860352540933e-10, 4.351146246705846e-11,
        -1.0425933497075892e-11, -1.199035041588724e-15, 1.3061995956892545e-12, -3.6248636887696887e-13, 8.255590861781691e-14,
    ],
    [ // c_23
        -0.020167744374910253, 0.0024952318047595907, -0.0006576294314099029, -8.52718826710167e-06, 0.000849767914789762,
        -0.00014148402756626087, 4.441982267152151e-05, 6.58696226812568e-08, -1.6134070364342576e-05, 3.6167024612158557e-06,
        -1.059359882110031e-06, -4.953719924545198e-10, 2.3465051986775521e-07, -6.308240860093785e-08, 1.706301960391895e-08,
        3.584727876444422e-12, -2.8415930210944684e-09, 8.267003044301591e-10, -2.0851506202205584e-10, -2.52587047911018e-14,
        2.8736149143140683e-11, -8.337086564583484e-12, 1.981321329824649e-12, 1.7473837311960991e-16, -2.3850985207593013e-13,
    ],
    [ // c_24
        -0.0004835149278999422, -0.0002335175485312709, 0.0034360380562665975, -0.0007103081376053316, 0.00026563878371704456,
        9.071228794241258e-07, -0.00012917035761608335, 3.2555775351574214e-05, -1.058897250610413e-05, -7.51931371828529e-09,
        2.8162470448843657e-06, -8.200880494616954e-07, 2.3885666886071723e-07, 6.470511378951322e-11, -4.546777090060529e-08,
        1.4053968839141033e-08, -3.7531256251162905e-09, -5.407040985580035e-13, 5.747355280631052e-10, -1.7507909244134307e-10,
        4.3588227923049235e-11, 4.366415844227665e-15, -5.724307650996896e-12, 1.5829216976357361e-12, -3.712617210391726e-13,
    ],
];

// ---------------------------------------------------------------------------
// Mathematical constants missing from `core::f64::consts`
// (use that module directly for LN_2, TAU, FRAC_2_SQRT_PI, FRAC_1_SQRT_2, ...)
// ---------------------------------------------------------------------------

/// Calculated in WolframAlpha [2^63]
pub const POW2_63: f64 = 9_223_372_036_854_775_808.0;

/// Calculated in WolframAlpha [ln(2^-1074)]
pub const LN_MIN_SUBNORMAL: f64 = -744.4400719213812623141072984460816341130871443029141429256103301;

/// Calculated in WolframAlpha [ln(pi)]
pub const LN_PI: f64 = 1.1447298858494001741434273513530587116472948129153115715136230714;

/// Calculated in WolframAlpha [ln(2pi)]
pub const LN_2PI: f64 = 1.8378770664093454835606594728112352797227949472755668256343030809;

/// Calculated in WolframAlpha [ln(2 / sqrt(pi))]
pub const LN_TWO_OVER_SQRT_PI: f64 = 0.1207822376352452223455184457816472122518527279025994683638684737;

/// Calculated in WolframAlpha [2 * sqrt(e / pi)]
pub const TWO_SQRT_E_OVER_PI: f64 = 1.8603827342052657173362492472666631120594218414085774528900012979;

/// Calculated in WolframAlpha [ln(2 * sqrt(e / pi))]
pub const LN_2_SQRT_E_OVER_PI: f64 = 0.6207822376352452223455184457816472122518527279025994683638684737;

/// Calculated in WolframAlpha [sqrt(pi)]
pub const SQRT_PI: f64 = 1.7724538509055160272981674833411451827975494561223871282138077898;

/// Calculated in WolframAlpha [ln(sqrt(2*pi))]
pub const LN_SQRT_2PI: f64 = 0.9189385332046727417803297364056176398613974736377834128171515404;

/// Calculated in WolframAlpha [1 / sqrt(2*pi)]
pub const ONE_OVER_SQRT_2PI: f64 = 0.3989422804014326779399460599343818684758586311649346576659258296;

/// Calculated in WolframAlpha [1 / sqrt(pi)]
pub const ONE_OVER_SQRT_PI: f64 = 0.5641895835477562869480794515607725858440506293289988568440857217;

/// Calculated in WolframAlpha [2^(-3/2)]
pub const TWO_POWER_MINUS_3_OVER_TWO: f64 = 0.3535533905932737622004221810524245196424179688442370182941699344;

/// Calculated in WolframAlpha [1 / sqrt(12)]
pub const ONE_OVER_SQRT_12: f64 = 0.2886751345948128822545743902509787278238008756350634380093011632;

/// Euler–Mascheroni constant γ
pub const EULER_MASCHERONI: f64 = 0.57721566490153286061;
