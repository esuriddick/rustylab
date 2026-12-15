//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_polars::{PyDataFrame, PySeries};
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use polars_arrow::array::{Array, PrimitiveArray, StructArray};
use rayon::prelude::*;
use serde::Deserialize;
use crate::stats::descriptive::moments::{
    expr_work, reduce, sample_from, series_moments, Moments, NanPolicy, Order, Sample,
};
use crate::constants::TTEST_PAR_MIN_COLS;
use crate::stats::prob_dists::t::{cdf, isf, ppf, sf};
use crate::utils::{polars_value_err, BroadcastIn, in_pool, dd_div, dd_mul, dd_sqrt, two_prod};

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
        Self { statistic: f64::NAN, pvalue: f64::NAN, df: f64::NAN, ci_lower: f64::NAN, ci_upper: f64::NAN }
    }
}

/// Turns one column's aggregate into a test result: the t statistic, its p-value, the
/// degrees of freedom and - when asked for - the confidence interval.
///
/// This is the whole test. The moments engine (`stats::descriptive::moments`) only counts
/// and adds up; nothing here touches Python, Polars or threads, which is what makes it
/// directly testable and what lets the eager form and the expression form share one
/// definition of the answer.
///
/// `df` is NaN when the policy is `propagate` and something was missing, but it is still
/// `n - 1` when the data merely contained an infinity.
pub fn ttest_from_stats(
    stats: &Moments,
    popmean: f64,
    confidence_level: Option<f64>,
    alternative: Alternative,
    nan_policy: NanPolicy,
) -> PMFResult<TTestOutcome> {
    // Input(s)
    if !(popmean.is_finite()) {
        return Err(PMFError::value("Parameter 'popmean' must be a finite value."));
    }

    if let Some(level) = confidence_level
        && (level < 0.0 || level > 1.0 || !(level.is_finite())) {
            return Err(PMFError::value(
                "Parameter 'confidence_level' must be within the interval [0; 1]."
            ));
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

    // M2 is formed exactly by the shared engine and rounded once; see `Moments::m2`.
    let m2: f64 = stats.m2();
    // Trust the min/max only while the shift itself stayed finite: if v − popmean
    // overflowed, the statistic is NaN and the interval has to follow it.
    let uniform: Option<f64> = stats.uniform.filter(|_| diff.is_finite());

    // A constant sample's mean is that value exactly; otherwise popmean + Σd/n is added in
    // double-double, so the mean is rounded once rather than once for Σd/n and again here.
    let mean: f64 = match uniform {
        Some(v) => v,
        None => stats.mean(),
    };

    // With the exact n·M2, both sem² = n·M2 / (df·n²) and t = Σd·√(df / n·M2) are taken in
    // double-double and rounded once each: t no longer inherits the roundings of the
    // variance, two divisions, the root and Σd/n (up to ~3 ulps, amplified by ~t² in a tail
    // p-value). Anything degenerate - a constant sample, a zero or subnormal n·M2, a quotient
    // out of range - keeps the f64 spelling below and its NaN/inf semantics.
    let exact: Option<(f64, f64)> = stats.nm2
        .filter(|&(h, _): &(f64, f64)| {
            uniform.is_none() && diff.is_finite() && h >= f64::MIN_POSITIVE
        })
        .map(|nm2: (f64, f64)| {
            let sem: (f64, f64) = dd_sqrt(dd_div(nm2, dd_mul(two_prod(df, n), (n, 0.0))));
            let t: (f64, f64) = dd_mul(stats.s1, dd_sqrt(dd_div((df, 0.0), nm2)));
            (sem.0 + sem.1, t.0 + t.1)
        })
        .filter(|&(sem, t): &(f64, f64)| sem.is_finite() && sem > 0.0 && t.is_finite());
    let sem: f64 = exact.map_or_else(|| (m2 / df / n).sqrt(), |(sem, _): (f64, f64)| sem);

    // `sem` is non-finite when the data held an infinity, which makes the variance NaN.
    // `sem` is exactly zero when every observation was identical: the test degenerates
    // to "is the mean the popmean", which is +/-inf if it is not and NaN if it is.
    let statistic: f64 = if !(sem.is_finite()) || !(diff.is_finite()) {
        f64::NAN
    } else if let Some((_, t)) = exact {
        t
    } else if sem > 0.0 {
        diff / sem
    } else if diff == 0.0 {
        f64::NAN
    } else if diff > 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };

    // `sf` and `cdf` reject a non-finite `x`, so an infinite statistic is answered from
    // the limit instead of being handed over.
    let pvalue: f64 = if statistic.is_nan() {
        f64::NAN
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
    // `crate::stats::prob_dists::t::interval` uses. `ppf`/`isf` reject scale <= 0 or
    // NaN, so the degenerate spreads are answered directly: a zero spread collapses
    // the interval onto the mean.
    let (ci_lower, ci_upper): (f64, f64) = match confidence_level {
        None => (f64::NAN, f64::NAN),
        Some(_) if !(sem.is_finite()) => (f64::NAN, f64::NAN),
        Some(_) if sem == 0.0 => match alternative {
            Alternative::TwoSided => (mean, mean)
            ,Alternative::Greater => (mean, f64::INFINITY)
            ,Alternative::Less    => (f64::NEG_INFINITY, mean),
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
            Alternative::Greater => (isf(level, df, mean, sem)?, f64::INFINITY),
            Alternative::Less    => (f64::NEG_INFINITY, ppf(level, df, mean, sem)?),
        },
    };

    let result: TTestOutcome = TTestOutcome { statistic, pvalue, df, ci_lower, ci_upper };

    // Output(s)
    return Ok(result);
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
    Ok(ca.iter().map(|v: Option<f64>| v.unwrap_or(f64::NAN)).collect())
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
///   statistic does not depend on how many threads ran or how the scan was split. The
///   statistic, the standard error and the mean are then each rounded once, from those
///   exact sums: the statistic is the nearest double to the true `t`.
/// * Integer columns (`Int64`, `UInt64`, `Int128`, `UInt128`) and lists of Python integers
///   are tested as the integers themselves rather than their nearest doubles, so values
///   beyond `2**53` lose nothing (up to `2**106` for a 128-bit or Python integer).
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
/// 1.6590301240125067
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

    let (names, sample): (Vec<PlSmallStr>, Sample) = sample_from(a, "ttest_1samp")?;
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

    // An overflowing sum keeps the error this function has always raised: a ValueError.
    let stats: Vec<Moments> = reduce(py, &sample, &popmeans, Order::Second, "ttest_1samp")?
        .into_iter()
        .map(|r: PMFResult<Moments>| {
            r.map_err(|e: PMFError| polars_value_err(polars_err!(ComputeError: "{}", e)))
        })
        .collect::<PyResult<Vec<Moments>>>()?;

    // Each column's test is independent and touches neither Python nor Polars, so a wide frame
    // is tested in parallel: with a confidence level, inverting the t distribution costs a few
    // microseconds a column. A narrow one stays on this thread (`TTEST_PAR_MIN_COLS`). Either
    // way the results come back in column order.
    let test = |(i, cs): (usize, &Moments)| -> PMFResult<TTestOutcome> {
        let level: Option<f64> = levels.as_ref().map(|v: &Vec<f64>| v[i]);
        ttest_from_stats(cs, popmeans[i], level, alt, pol)
    };
    let outcomes: Vec<PMFResult<TTestOutcome>> = if k < TTEST_PAR_MIN_COLS {
        stats.iter().enumerate().map(test).collect()
    } else {
        py.detach(|| in_pool(|| stats.par_iter().enumerate().map(test).collect()))
    };

    // A parameter error - a non-finite popmean, a confidence level outside [0; 1], or a
    // `raise` policy meeting missing data - is the caller's mistake, not one column's bad
    // luck, so it fails the whole frame rather than reporting NaN for one column. The first
    // failing column is the one reported, whatever order the threads finished in.
    let mut statistic: Vec<f64> = Vec::with_capacity(k);
    let mut pvalue: Vec<f64> = Vec::with_capacity(k);
    let mut dfs: Vec<f64> = Vec::with_capacity(k);
    let mut ci_lower: Vec<f64> = Vec::with_capacity(k);
    let mut ci_upper: Vec<f64> = Vec::with_capacity(k);

    for r in outcomes {
        let out: TTestOutcome = r?;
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
/// The parameters the Python wrapper serialises into every plugin call.
///
/// `popmean` and `confidence_level` can be expressions, and then travel as input columns after
/// the data, in that order. A plain number travels here instead: under `group_by`, Polars
/// charges a plugin that takes literal input columns *and* returns a struct ~12 us a group -
/// several times what the test itself costs - against ~2 us for the struct alone. The value
/// is the one the literal column carried (the wrapper only sends numbers that convert to f64
/// exactly), so the answer does not depend on the route.
#[derive(Deserialize)]
struct TTestKwargs {
    alternative: String,
    nan_policy: String,
    /// `popmean` as a number. `None`: it is the next input column.
    #[serde(default)]
    popmean: Option<f64>,
    /// `confidence_level` as a number, or `None` for no interval - when `level_is_value`.
    #[serde(default)]
    confidence_level: Option<f64>,
    /// Whether `confidence_level` came as a value here rather than as the next input column.
    #[serde(default)]
    level_is_value: bool,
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

    // Each parameter not sent as a value is the next input column, read in this order.
    let mut columns = inputs[1..].iter();
    let mut column = |name: &str| -> PolarsResult<Option<f64>> {
        match columns.next() {
            Some(s) => expr_param(s, name),
            None => polars_bail!(ComputeError: "'{}' was not passed to the plugin", name),
        }
    };
    let popmean: f64 = match kwargs.popmean {
        Some(v) => v,
        None => column("popmean")?.unwrap_or(f64::NAN),
    };
    let level: Option<f64> = if kwargs.level_is_value {
        kwargs.confidence_level
    } else {
        column("confidence_level")?
    };

    // A bad parameter reports NaN for the cell, and a non-finite shift cannot be folded
    // with in any case.
    if !popmean.is_finite() {
        return Ok(TTestOutcome::nan());
    }

    let s: &Series = &inputs[0];
    let stats: Moments = expr_work(s.len(), || series_moments(s, popmean, Order::Second, "ttest_1samp"))?
        .map_err(|e: PMFError| polars_err!(ComputeError: "{}", e))?;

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
    Ok(Field::new(input_fields[0].name().clone(), ttest_struct_dtype().0.clone()))
}

/// The struct's dtype, in both type systems, built once: `StructChunked::from_series`
/// rebuilds both, and checks the five field names for duplicates, on every call. Small
/// (~0.05 us a group, ~1% of a 10-row group's cost), but free once built.
fn ttest_struct_dtype() -> &'static (DataType, ArrowDataType) {
    static DTYPE: std::sync::OnceLock<(DataType, ArrowDataType)> = std::sync::OnceLock::new();
    DTYPE.get_or_init(|| {
        let fields: Vec<Field> = TTEST_FIELDS.iter()
            .map(|n| Field::new(PlSmallStr::from_static(n), DataType::Float64))
            .collect();
        let dtype: DataType = DataType::Struct(fields);
        let arrow: ArrowDataType = dtype.to_physical().to_arrow(CompatLevel::newest());
        (dtype, arrow)
    })
}

/// The whole test as a one-row struct: one fold of the column per group. A field holds NaN,
/// not null, for a degenerate test: the eager frame reports NaN and the two forms have to
/// agree.
#[polars_expr(output_type_func = ttest_1samp_output)]
fn stats_ttest_1samp_expr(inputs: &[Series], kwargs: TTestKwargs) -> PolarsResult<Series> {
    let out: TTestOutcome = ttest_1samp_expr_outcome(inputs, &kwargs)?;
    let vals = [out.statistic, out.pvalue, out.df, out.ci_lower, out.ci_upper];
    let (dtype, arrow): &(DataType, ArrowDataType) = ttest_struct_dtype();
    let children: Vec<Box<dyn Array>> = vals.iter()
        .map(|&v: &f64| PrimitiveArray::<f64>::from_vec(vec![v]).boxed())
        .collect();
    let arr: Box<dyn Array> = StructArray::new(arrow.clone(), 1, children, None).boxed();
    // SAFETY: `arr` is a StructArray of `arrow`, which is `dtype` converted to Arrow, and
    // its five children are one-row Float64 arrays, as `dtype`'s fields declare.
    let ca: StructChunked = unsafe {
        StructChunked::from_chunks_and_dtype(inputs[0].name().clone(), vec![arr], dtype.clone())
    };
    Ok(ca.into_series())
}
