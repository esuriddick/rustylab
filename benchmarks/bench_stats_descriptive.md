```python
#-----------------------------------------------------------------------------#
# ---- NATIVE MODULES
#-----------------------------------------------------------------------------#
import os
import platform
import sys
import getpass
import math
import random
import statistics
import subprocess
import textwrap
from fractions import Fraction
from timeit import timeit
from datetime import datetime
from zoneinfo import ZoneInfo

#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import numpy as np
import polars as pl
from rustylab import expr, stats
from rustylab import stats as rl
```


```python
current_date_and_time = datetime.now(ZoneInfo("GMT"))
timezone_name = current_date_and_time.tzinfo.key 
datetime_now_formatted = current_date_and_time.strftime("%d %B %Y (%H:%M:%S)")
print(f"Username: {getpass.getuser()}")
print(f"Operating System: {platform.system()}")
print(f"Python version: {sys.version_info.major}.{sys.version_info.minor}")
print(f"Polars version: {pl.__version__}")

def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()

# RustyLab runs its parallel work on a pool of its own, and Polars runs expressions - RustyLab's
# plugins included - on another, so the timings depend on the size of both.
logical_cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()

def rustylab_threads():
    """The size of RustyLab's pool, worked out as `pool` in src/utils.rs does: from
    RUSTYLAB_MAX_THREADS if it is set, else from POLARS_MAX_THREADS, and every available core
    when the variable read is not a positive integer."""
    v = os.environ.get("RUSTYLAB_MAX_THREADS", os.environ.get("POLARS_MAX_THREADS"))
    digits = v[1:] if v and v.startswith("+") else v
    if digits and digits.isascii() and digits.isdigit() and int(digits) > 0:
        return int(digits)
    return logical_cores

print(f"CPU: {cpu_model()} ({logical_cores} logical cores available)")
print(f"Polars threads: {pl.thread_pool_size()}")
print(f"RustyLab threads: {rustylab_threads()}")
print(f"Benchmark execution: {datetime_now_formatted} (Timezone: {timezone_name})")
```

    Username: esuriddick
    Operating System: Linux
    Python version: 3.12
    Polars version: 1.43.2
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 15 December 2026 (09:59:41) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
benchmark_rows = []

def agree(rustylab_out, polars_out):
    """Both libraries must give the same answer before either is timed. Polars does not
    sum exactly, so the comparison is approximate; the accuracy cell at the end measures
    by how much."""
    a = rustylab_out.row(0) if isinstance(rustylab_out, pl.DataFrame) else (rustylab_out,)
    b = polars_out.row(0) if isinstance(polars_out, pl.DataFrame) else (polars_out,)
    assert len(a) == len(b), (a, b)
    for x, y in zip(a, b):
        assert math.isclose(x, y, rel_tol = 1e-6, abs_tol = 1e-12), (x, y)

# Timing method. A test's `runs` calls are split into REPEATS samples per side, taken in turn
# (RustyLab, Polars, RustyLab, ...), so a slow spell on the machine hits both sides alike and the
# total work stays what one `timeit` of `runs` calls was. Each time is the median of its samples,
# and the spread - their interquartile range over the median - says how far to trust it.
REPEATS = 7          # samples per side
MIN_SAMPLE_S = 0.01  # a sample lasts at least this long: a sub-µs call is looped, never timed alone
MAX_SIDE_S = 30.0    # fewer samples for a call so slow that REPEATS of them would take longer
NOISY = 0.10         # a spread above this marks a test as noisy

print(f"Timing: median of up to {REPEATS} interleaved samples per side, each at least "
      f"{MIN_SAMPLE_S * 1_000:.0f} ms long; a spread above {NOISY:.0%} marks a test as noisy.")

def plan_samples(fn, runs):
    """Calls per sample and samples, from one timed call (which also warms `fn` up again)."""
    one = max(timeit(fn, number = 1), 1e-9)
    number = max(math.ceil(runs / REPEATS), math.ceil(MIN_SAMPLE_S / one), 1)
    repeats = max(1, min(REPEATS, int(MAX_SIDE_S // (one * number))))
    return number, repeats

def summarise(samples):
    """Median seconds per call, and the spread of the samples around it: their interquartile
    range over the median, which one stray sample (a page fault, a thread waking late) cannot
    move the way it moves the range. A single sample has no spread to report."""
    middle = statistics.median(samples)
    if len(samples) < 2:
        return middle, 0.0
    q1, _, q3 = statistics.quantiles(samples, n = 4, method = "inclusive")
    return middle, (q3 - q1) / middle

def time_sides(fns, runs):
    """Times each function in `fns` in interleaved samples: [(seconds per call, spread), ...]."""
    plans = [plan_samples(fn, runs) for fn in fns]
    samples = [[] for _ in fns]
    for i in range(max(repeats for _, repeats in plans)):
        for fn, (number, repeats), taken in zip(fns, plans, samples):
            if i < repeats:
                taken.append(timeit(fn, number = number) / number)
    return [summarise(taken) for taken in samples]

def compare(group, function, rustylab_fn, polars_fn, runs):
    # Doubles as a correctness check, and warms both functions before the first sample.
    agree(rustylab_fn(), polars_fn())

    ((rustylab_time_per_call, rustylab_spread),
     (alt_func_time_per_call, alt_func_spread)) = time_sides([rustylab_fn, polars_fn], runs)

    print(f"\n---- Function '{function}' ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs (spread {rustylab_spread:.1%}).")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nPolars function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs (spread {alt_func_spread:.1%}).")
    print(f"Polars function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    benchmark_rows.append({
        "input": group,
        "function": function,
        "rustylab_ms": rustylab_time_per_call * 1_000,
        "polars_ms": alt_func_time_per_call * 1_000,
        "ratio": ratio,
        "spread": max(rustylab_spread, alt_func_spread),
    })
    noisy = " (noisy: read with care)" if max(rustylab_spread, alt_func_spread) > NOISY else ""
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}{noisy}.")
```

    Timing: median of up to 7 interleaved samples per side, each at least 10 ms long; a spread above 10% marks a test as noisy.



```python
#-----------------------------------------------------------------------------#
# ---- DATA
#-----------------------------------------------------------------------------#
n = 1_000_000

# Passed explicitly to both libraries, so the comparison does not depend on either default
DDOF = 1

# Between two observations, so `quantile` interpolates rather than reading one of them
Q = 0.9

df = pl.DataFrame({
    # Well conditioned: mean near zero, unit spread
    "well": stats.norm.rvs(size = n, random_state = 0),

    # Badly conditioned: a mean 1e9 standard deviations from zero, like a timestamp column
    "offset": stats.norm.rvs(size = n, random_state = 1) + 1e9,

    # Integers, which both libraries cast to Float64
    "int": pl.int_range(0, n, dtype = pl.Int64, eager = True) % 1_000,
})
series = df["offset"]
values = series.to_list()
lf = df.lazy()

# The data holds no null or NaN, so the default 'propagate' policy and Polars' null-skipping
# give the same answers, and `len` (which counts every row under 'propagate') is `Series.len`.
SERIES_FUNCTIONS = {
    "len":  (rl.len,                             lambda s: s.len()),
    "sum":  (rl.sum,                             lambda s: s.sum()),
    "mean": (rl.mean,                            lambda s: s.mean()),
    "var":  (lambda a: rl.var(a, ddof = DDOF),   lambda s: s.var(ddof = DDOF)),
    "std":  (lambda a: rl.std(a, ddof = DDOF),   lambda s: s.std(ddof = DDOF)),
    "quantile": (lambda a: rl.quantile(a, Q),    lambda s: s.quantile(Q, interpolation = "linear")),
    "median": (rl.median,                        lambda s: s.median()),
    "min":  (rl.min,                             lambda s: s.min()),
    "max":  (rl.max,                             lambda s: s.max()),
}
ORDER_FUNCTIONS = ("quantile", "median", "min", "max")

# Both sides return a one-row frame with the same column names
FRAME_FUNCTIONS = {
    "len":  (rl.len,                             lambda f: f.select(pl.all().len())),
    "sum":  (rl.sum,                             lambda f: f.sum()),
    "mean": (rl.mean,                            lambda f: f.mean()),
    "var":  (lambda a: rl.var(a, ddof = DDOF),   lambda f: f.var(ddof = DDOF)),
    "std":  (lambda a: rl.std(a, ddof = DDOF),   lambda f: f.std(ddof = DDOF)),
    "quantile": (lambda a: rl.quantile(a, Q),    lambda f: f.quantile(Q, interpolation = "linear")),
    "median": (rl.median,                        lambda f: f.median()),
    "min":  (rl.min,                             lambda f: f.min()),
    "max":  (rl.max,                             lambda f: f.max()),
}

d = expr.stats
EXPR_FUNCTIONS = {
    "len":  (d.len,                              lambda c: pl.col(c).len()),
    "sum":  (d.sum,                              lambda c: pl.col(c).sum()),
    "mean": (d.mean,                             lambda c: pl.col(c).mean()),
    "var":  (lambda c: d.var(c, ddof = DDOF),    lambda c: pl.col(c).var(ddof = DDOF)),
    "std":  (lambda c: d.std(c, ddof = DDOF),    lambda c: pl.col(c).std(ddof = DDOF)),
    "quantile": (lambda c: d.quantile(c, Q),     lambda c: pl.col(c).quantile(Q, interpolation = "linear")),
    "median": (d.median,                         lambda c: pl.col(c).median()),
    "min":  (d.min,                              lambda c: pl.col(c).min()),
    "max":  (d.max,                              lambda c: pl.col(c).max()),
}

print(f"Rows: {n:,}. Columns: {df.columns}. ddof: {DDOF}.")
```

    Rows: 1,000,000. Columns: ['well', 'offset', 'int']. ddof: 1.



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - CALL OVERHEAD
#-----------------------------------------------------------------------------#
RUNS = 100
small = [0.1, 0.2, 0.3]

print(f"Number of runs: {RUNS}. Values per call: {len(small)}.")
compare("overhead", "mean", lambda: rl.mean(small), lambda: pl.Series(small).mean(), RUNS)
```

    Number of runs: 100. Values per call: 3.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 0.45 µs (spread 29.1%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 2.59 µs (spread 11.7%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 5.80x quicker (noisy: read with care).



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - LIST - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100

# Both sides pay for turning the list into a column: RustyLab inside the call, Polars
# through `pl.Series(values)`, which is what a Polars user has to write.
print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Column: 'offset'.")
for function, (rustylab_fn, polars_fn) in SERIES_FUNCTIONS.items():
    compare("list", function,
            lambda: rustylab_fn(values),
            lambda: polars_fn(pl.Series(values)),
            RUNS)
```

    Number of runs: 100. Rows per call: 1,000,000. Column: 'offset'.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 17161.14 µs (spread 1.5%).
    RustyLab ms per call: 17.16 ms.
    
    Polars function µs per call: 13145.69 µs (spread 1.9%).
    Polars function ms per call: 13.15 ms.
    
    RustyLab is 0.77x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 18256.01 µs (spread 1.1%).
    RustyLab ms per call: 18.26 ms.
    
    Polars function µs per call: 13143.47 µs (spread 3.6%).
    Polars function ms per call: 13.14 ms.
    
    RustyLab is 0.72x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 18154.64 µs (spread 5.2%).
    RustyLab ms per call: 18.15 ms.
    
    Polars function µs per call: 12712.28 µs (spread 5.5%).
    Polars function ms per call: 12.71 ms.
    
    RustyLab is 0.70x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 18415.29 µs (spread 2.6%).
    RustyLab ms per call: 18.42 ms.
    
    Polars function µs per call: 13424.61 µs (spread 2.1%).
    Polars function ms per call: 13.42 ms.
    
    RustyLab is 0.73x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 18499.91 µs (spread 0.8%).
    RustyLab ms per call: 18.50 ms.
    
    Polars function µs per call: 13562.48 µs (spread 1.7%).
    Polars function ms per call: 13.56 ms.
    
    RustyLab is 0.73x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 20107.05 µs (spread 2.7%).
    RustyLab ms per call: 20.11 ms.
    
    Polars function µs per call: 15026.46 µs (spread 1.4%).
    Polars function ms per call: 15.03 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 19766.66 µs (spread 6.1%).
    RustyLab ms per call: 19.77 ms.
    
    Polars function µs per call: 15799.58 µs (spread 2.4%).
    Polars function ms per call: 15.80 ms.
    
    RustyLab is 0.80x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 17928.65 µs (spread 2.2%).
    RustyLab ms per call: 17.93 ms.
    
    Polars function µs per call: 13521.97 µs (spread 1.9%).
    Polars function ms per call: 13.52 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 17888.46 µs (spread 2.1%).
    RustyLab ms per call: 17.89 ms.
    
    Polars function µs per call: 13122.90 µs (spread 1.6%).
    Polars function ms per call: 13.12 ms.
    
    RustyLab is 0.73x slower.



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - PL.SERIES - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100

print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Column: 'offset'.")
for function, (rustylab_fn, polars_fn) in SERIES_FUNCTIONS.items():
    compare("series", function,
            lambda: rustylab_fn(series),
            lambda: polars_fn(series),
            RUNS)
```

    Number of runs: 100. Rows per call: 1,000,000. Column: 'offset'.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 0.98 µs (spread 19.8%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.08 µs (spread 25.2%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.08x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 592.13 µs (spread 7.8%).
    RustyLab ms per call: 0.59 ms.
    
    Polars function µs per call: 104.50 µs (spread 13.7%).
    Polars function ms per call: 0.10 ms.
    
    RustyLab is 0.18x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 574.21 µs (spread 110.4%).
    RustyLab ms per call: 0.57 ms.
    
    Polars function µs per call: 94.69 µs (spread 17.1%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 0.16x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 765.21 µs (spread 6.6%).
    RustyLab ms per call: 0.77 ms.
    
    Polars function µs per call: 565.46 µs (spread 6.7%).
    Polars function ms per call: 0.57 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 885.26 µs (spread 22.4%).
    RustyLab ms per call: 0.89 ms.
    
    Polars function µs per call: 609.81 µs (spread 13.7%).
    Polars function ms per call: 0.61 ms.
    
    RustyLab is 0.69x slower (noisy: read with care).
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2308.71 µs (spread 5.0%).
    RustyLab ms per call: 2.31 ms.
    
    Polars function µs per call: 1404.69 µs (spread 8.4%).
    Polars function ms per call: 1.40 ms.
    
    RustyLab is 0.61x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2178.56 µs (spread 2.4%).
    RustyLab ms per call: 2.18 ms.
    
    Polars function µs per call: 1979.56 µs (spread 5.3%).
    Polars function ms per call: 1.98 ms.
    
    RustyLab is 0.91x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 57.19 µs (spread 13.0%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 134.36 µs (spread 0.6%).
    Polars function ms per call: 0.13 ms.
    
    RustyLab is 2.35x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 61.75 µs (spread 21.7%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 135.63 µs (spread 1.5%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.20x quicker (noisy: read with care).



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - PL.DATAFRAME - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100

print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Columns: {df.width}.")
for function, (rustylab_fn, polars_fn) in FRAME_FUNCTIONS.items():
    compare("dataframe", function,
            lambda: rustylab_fn(df),
            lambda: polars_fn(df),
            RUNS)
```

    Number of runs: 100. Rows per call: 1,000,000. Columns: 3.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 14.60 µs (spread 7.5%).
    RustyLab ms per call: 0.01 ms.
    
    Polars function µs per call: 69.53 µs (spread 19.0%).
    Polars function ms per call: 0.07 ms.
    
    RustyLab is 4.76x quicker (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1170.15 µs (spread 8.8%).
    RustyLab ms per call: 1.17 ms.
    
    Polars function µs per call: 472.22 µs (spread 21.6%).
    Polars function ms per call: 0.47 ms.
    
    RustyLab is 0.40x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 995.62 µs (spread 3.5%).
    RustyLab ms per call: 1.00 ms.
    
    Polars function µs per call: 383.12 µs (spread 2.1%).
    Polars function ms per call: 0.38 ms.
    
    RustyLab is 0.38x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2237.67 µs (spread 24.8%).
    RustyLab ms per call: 2.24 ms.
    
    Polars function µs per call: 977.75 µs (spread 29.3%).
    Polars function ms per call: 0.98 ms.
    
    RustyLab is 0.44x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2248.06 µs (spread 4.8%).
    RustyLab ms per call: 2.25 ms.
    
    Polars function µs per call: 839.26 µs (spread 14.2%).
    Polars function ms per call: 0.84 ms.
    
    RustyLab is 0.37x slower (noisy: read with care).
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3444.44 µs (spread 6.9%).
    RustyLab ms per call: 3.44 ms.
    
    Polars function µs per call: 3655.96 µs (spread 11.8%).
    Polars function ms per call: 3.66 ms.
    
    RustyLab is 1.06x quicker (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3319.87 µs (spread 12.2%).
    RustyLab ms per call: 3.32 ms.
    
    Polars function µs per call: 3464.34 µs (spread 9.8%).
    Polars function ms per call: 3.46 ms.
    
    RustyLab is 1.04x quicker (noisy: read with care).
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 465.86 µs (spread 3.5%).
    RustyLab ms per call: 0.47 ms.
    
    Polars function µs per call: 398.00 µs (spread 4.8%).
    Polars function ms per call: 0.40 ms.
    
    RustyLab is 0.85x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 478.13 µs (spread 4.8%).
    RustyLab ms per call: 0.48 ms.
    
    Polars function µs per call: 397.33 µs (spread 17.0%).
    Polars function ms per call: 0.40 ms.
    
    RustyLab is 0.83x slower (noisy: read with care).



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - PL.LAZYFRAME - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100

# RustyLab always pulls the query through the streaming engine, one batch at a time.
# Polars is timed twice: with its default (in-memory) engine, which is what `collect()`
# does, and with the streaming engine, which is the like-for-like comparison.
print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Columns: {df.width}.")

print("\n======== Polars in-memory engine ========")
for function, (rustylab_fn, polars_fn) in FRAME_FUNCTIONS.items():
    compare("lazyframe", function,
            lambda: rustylab_fn(lf),
            lambda: polars_fn(lf).collect(),
            RUNS)

print("\n======== Polars streaming engine ========")
for function, (rustylab_fn, polars_fn) in FRAME_FUNCTIONS.items():
    compare("lazyframe (streaming)", function,
            lambda: rustylab_fn(lf),
            lambda: polars_fn(lf).collect(engine = "streaming"),
            RUNS)
```

    Number of runs: 100. Rows per call: 1,000,000. Columns: 3.
    
    ======== Polars in-memory engine ========
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 201.02 µs (spread 12.8%).
    RustyLab ms per call: 0.20 ms.
    
    Polars function µs per call: 60.96 µs (spread 12.5%).
    Polars function ms per call: 0.06 ms.
    
    RustyLab is 0.30x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1423.63 µs (spread 14.7%).
    RustyLab ms per call: 1.42 ms.
    
    Polars function µs per call: 464.54 µs (spread 23.1%).
    Polars function ms per call: 0.46 ms.
    
    RustyLab is 0.33x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1663.99 µs (spread 11.2%).
    RustyLab ms per call: 1.66 ms.
    
    Polars function µs per call: 463.79 µs (spread 11.2%).
    Polars function ms per call: 0.46 ms.
    
    RustyLab is 0.28x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2748.19 µs (spread 3.3%).
    RustyLab ms per call: 2.75 ms.
    
    Polars function µs per call: 836.28 µs (spread 10.1%).
    Polars function ms per call: 0.84 ms.
    
    RustyLab is 0.30x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2781.26 µs (spread 3.7%).
    RustyLab ms per call: 2.78 ms.
    
    Polars function µs per call: 934.73 µs (spread 9.3%).
    Polars function ms per call: 0.93 ms.
    
    RustyLab is 0.34x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 5244.56 µs (spread 4.0%).
    RustyLab ms per call: 5.24 ms.
    
    Polars function µs per call: 3592.56 µs (spread 10.0%).
    Polars function ms per call: 3.59 ms.
    
    RustyLab is 0.69x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 4894.13 µs (spread 2.8%).
    RustyLab ms per call: 4.89 ms.
    
    Polars function µs per call: 3624.68 µs (spread 4.4%).
    Polars function ms per call: 3.62 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 824.90 µs (spread 12.0%).
    RustyLab ms per call: 0.82 ms.
    
    Polars function µs per call: 409.52 µs (spread 5.6%).
    Polars function ms per call: 0.41 ms.
    
    RustyLab is 0.50x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 841.65 µs (spread 8.6%).
    RustyLab ms per call: 0.84 ms.
    
    Polars function µs per call: 386.60 µs (spread 3.5%).
    Polars function ms per call: 0.39 ms.
    
    RustyLab is 0.46x slower.
    
    ======== Polars streaming engine ========
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 212.08 µs (spread 4.5%).
    RustyLab ms per call: 0.21 ms.
    
    Polars function µs per call: 127.84 µs (spread 13.7%).
    Polars function ms per call: 0.13 ms.
    
    RustyLab is 0.60x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1477.25 µs (spread 10.3%).
    RustyLab ms per call: 1.48 ms.
    
    Polars function µs per call: 477.23 µs (spread 7.4%).
    Polars function ms per call: 0.48 ms.
    
    RustyLab is 0.32x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1425.28 µs (spread 3.6%).
    RustyLab ms per call: 1.43 ms.
    
    Polars function µs per call: 477.15 µs (spread 2.4%).
    Polars function ms per call: 0.48 ms.
    
    RustyLab is 0.33x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2821.30 µs (spread 2.8%).
    RustyLab ms per call: 2.82 ms.
    
    Polars function µs per call: 624.04 µs (spread 6.8%).
    Polars function ms per call: 0.62 ms.
    
    RustyLab is 0.22x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2790.65 µs (spread 3.3%).
    RustyLab ms per call: 2.79 ms.
    
    Polars function µs per call: 630.94 µs (spread 5.1%).
    Polars function ms per call: 0.63 ms.
    
    RustyLab is 0.23x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 5476.77 µs (spread 8.1%).
    RustyLab ms per call: 5.48 ms.
    
    Polars function µs per call: 12772.05 µs (spread 10.0%).
    Polars function ms per call: 12.77 ms.
    
    RustyLab is 2.33x quicker (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 5125.15 µs (spread 4.9%).
    RustyLab ms per call: 5.13 ms.
    
    Polars function µs per call: 12038.19 µs (spread 0.8%).
    Polars function ms per call: 12.04 ms.
    
    RustyLab is 2.35x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 836.22 µs (spread 5.4%).
    RustyLab ms per call: 0.84 ms.
    
    Polars function µs per call: 488.32 µs (spread 2.5%).
    Polars function ms per call: 0.49 ms.
    
    RustyLab is 0.58x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 908.44 µs (spread 6.1%).
    RustyLab ms per call: 0.91 ms.
    
    Polars function µs per call: 489.27 µs (spread 3.6%).
    Polars function ms per call: 0.49 ms.
    
    RustyLab is 0.54x slower.



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - WIDE FRAMES - 2,048 COLUMNS
#-----------------------------------------------------------------------------#
RUNS = 100
wide_cols, wide_rows = 2_048, 8_192

# Many short columns: per-slice setup dominates here, not the per-row fold. A LazyFrame this
# wide streams 1,024-row batches (the FSUM_BATCH_MIN_ROWS floor), so every column is folded
# as eight 1,024-row slices - the shortest slices that still take the bucketed path.
wide = pl.DataFrame(
    np.random.default_rng(2).standard_normal((wide_rows, wide_cols)),
    schema = [f"c{i}" for i in range(wide_cols)],
)
wide_lf = wide.lazy()

print(f"Number of runs: {RUNS}. Rows: {wide_rows:,}. Columns: {wide_cols:,}.")
for function, (rustylab_fn, polars_fn) in FRAME_FUNCTIONS.items():
    compare("wide dataframe", function,
            lambda: rustylab_fn(wide),
            lambda: polars_fn(wide),
            RUNS)

for function, (rustylab_fn, polars_fn) in FRAME_FUNCTIONS.items():
    compare("wide lazyframe (streaming)", function,
            lambda: rustylab_fn(wide_lf),
            lambda: polars_fn(wide_lf).collect(engine = "streaming"),
            1 if function == "quantile" else RUNS)
```

    Number of runs: 100. Rows: 8,192. Columns: 2,048.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 3227.80 µs (spread 5.8%).
    RustyLab ms per call: 3.23 ms.
    
    Polars function µs per call: 2599.26 µs (spread 9.7%).
    Polars function ms per call: 2.60 ms.
    
    RustyLab is 0.81x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 11219.57 µs (spread 1.7%).
    RustyLab ms per call: 11.22 ms.
    
    Polars function µs per call: 5531.32 µs (spread 3.6%).
    Polars function ms per call: 5.53 ms.
    
    RustyLab is 0.49x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 11259.67 µs (spread 2.9%).
    RustyLab ms per call: 11.26 ms.
    
    Polars function µs per call: 5586.79 µs (spread 2.0%).
    Polars function ms per call: 5.59 ms.
    
    RustyLab is 0.50x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 16058.98 µs (spread 1.9%).
    RustyLab ms per call: 16.06 ms.
    
    Polars function µs per call: 5473.06 µs (spread 1.3%).
    Polars function ms per call: 5.47 ms.
    
    RustyLab is 0.34x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 16042.46 µs (spread 4.0%).
    RustyLab ms per call: 16.04 ms.
    
    Polars function µs per call: 5490.32 µs (spread 1.7%).
    Polars function ms per call: 5.49 ms.
    
    RustyLab is 0.34x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 9245.27 µs (spread 1.3%).
    RustyLab ms per call: 9.25 ms.
    
    Polars function µs per call: 9238.69 µs (spread 0.4%).
    Polars function ms per call: 9.24 ms.
    
    RustyLab is 1.00x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 9170.52 µs (spread 2.3%).
    RustyLab ms per call: 9.17 ms.
    
    Polars function µs per call: 6857.48 µs (spread 1.8%).
    Polars function ms per call: 6.86 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 7219.83 µs (spread 3.5%).
    RustyLab ms per call: 7.22 ms.
    
    Polars function µs per call: 5532.98 µs (spread 2.6%).
    Polars function ms per call: 5.53 ms.
    
    RustyLab is 0.77x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 7216.35 µs (spread 5.7%).
    RustyLab ms per call: 7.22 ms.
    
    Polars function µs per call: 5840.17 µs (spread 2.7%).
    Polars function ms per call: 5.84 ms.
    
    RustyLab is 0.81x slower.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 15630.71 µs (spread 1.8%).
    RustyLab ms per call: 15.63 ms.
    
    Polars function µs per call: 9819.02 µs (spread 3.7%).
    Polars function ms per call: 9.82 ms.
    
    RustyLab is 0.63x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 30298.52 µs (spread 2.7%).
    RustyLab ms per call: 30.30 ms.
    
    Polars function µs per call: 13607.68 µs (spread 1.6%).
    Polars function ms per call: 13.61 ms.
    
    RustyLab is 0.45x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 30349.55 µs (spread 1.2%).
    RustyLab ms per call: 30.35 ms.
    
    Polars function µs per call: 13832.24 µs (spread 1.9%).
    Polars function ms per call: 13.83 ms.
    
    RustyLab is 0.46x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 39817.94 µs (spread 2.2%).
    RustyLab ms per call: 39.82 ms.
    
    Polars function µs per call: 14849.72 µs (spread 2.4%).
    Polars function ms per call: 14.85 ms.
    
    RustyLab is 0.37x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 39224.91 µs (spread 1.5%).
    RustyLab ms per call: 39.22 ms.
    
    Polars function µs per call: 14990.15 µs (spread 2.8%).
    Polars function ms per call: 14.99 ms.
    
    RustyLab is 0.38x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 82719.46 µs (spread 4.9%).
    RustyLab ms per call: 82.72 ms.
    
    Polars function µs per call: 18010026.48 µs (spread 0.0%).
    Polars function ms per call: 18010.03 ms.
    
    RustyLab is 217.72x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 90355.76 µs (spread 1.2%).
    RustyLab ms per call: 90.36 ms.
    
    Polars function µs per call: 210485.02 µs (spread 2.3%).
    Polars function ms per call: 210.49 ms.
    
    RustyLab is 2.33x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 25883.31 µs (spread 1.7%).
    RustyLab ms per call: 25.88 ms.
    
    Polars function µs per call: 14819.20 µs (spread 2.8%).
    Polars function ms per call: 14.82 ms.
    
    RustyLab is 0.57x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 25916.57 µs (spread 1.9%).
    RustyLab ms per call: 25.92 ms.
    
    Polars function µs per call: 14581.94 µs (spread 2.5%).
    Polars function ms per call: 14.58 ms.
    
    RustyLab is 0.56x slower.



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - EXPRESSION - SELECT - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100

print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Columns: {df.width}.")
for function, (rustylab_expr, polars_expr) in EXPR_FUNCTIONS.items():
    compare("expression (select)", function,
            lambda: df.select(rustylab_expr(c) for c in df.columns),
            lambda: df.select(polars_expr(c) for c in df.columns),
            RUNS)
```

    Number of runs: 100. Rows per call: 1,000,000. Columns: 3.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 102.55 µs (spread 20.8%).
    RustyLab ms per call: 0.10 ms.
    
    Polars function µs per call: 56.51 µs (spread 12.1%).
    Polars function ms per call: 0.06 ms.
    
    RustyLab is 0.55x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1594.57 µs (spread 32.0%).
    RustyLab ms per call: 1.59 ms.
    
    Polars function µs per call: 584.08 µs (spread 11.7%).
    Polars function ms per call: 0.58 ms.
    
    RustyLab is 0.37x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1217.36 µs (spread 16.9%).
    RustyLab ms per call: 1.22 ms.
    
    Polars function µs per call: 461.38 µs (spread 19.5%).
    Polars function ms per call: 0.46 ms.
    
    RustyLab is 0.38x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2368.98 µs (spread 6.7%).
    RustyLab ms per call: 2.37 ms.
    
    Polars function µs per call: 848.80 µs (spread 10.0%).
    Polars function ms per call: 0.85 ms.
    
    RustyLab is 0.36x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2368.16 µs (spread 4.4%).
    RustyLab ms per call: 2.37 ms.
    
    Polars function µs per call: 852.01 µs (spread 8.0%).
    Polars function ms per call: 0.85 ms.
    
    RustyLab is 0.36x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 4059.10 µs (spread 9.7%).
    RustyLab ms per call: 4.06 ms.
    
    Polars function µs per call: 3519.47 µs (spread 4.7%).
    Polars function ms per call: 3.52 ms.
    
    RustyLab is 0.87x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3806.53 µs (spread 1.6%).
    RustyLab ms per call: 3.81 ms.
    
    Polars function µs per call: 3591.12 µs (spread 8.3%).
    Polars function ms per call: 3.59 ms.
    
    RustyLab is 0.94x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 573.33 µs (spread 8.4%).
    RustyLab ms per call: 0.57 ms.
    
    Polars function µs per call: 409.24 µs (spread 3.1%).
    Polars function ms per call: 0.41 ms.
    
    RustyLab is 0.71x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 585.00 µs (spread 3.7%).
    RustyLab ms per call: 0.59 ms.
    
    Polars function µs per call: 441.19 µs (spread 3.8%).
    Polars function ms per call: 0.44 ms.
    
    RustyLab is 0.75x slower.



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - EXPRESSION - GROUP_BY - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100
n_groups = 1_000
dg = df.with_columns(g = pl.int_range(0, n, eager = True) % n_groups)

# The plugin is called once per group, so this measures per-call overhead as much as the
# fold. The per-group results are summed into one number so that `agree` can compare them.
def grouped(e):
    return (dg.group_by("g")
              .agg(e("offset"))
              .select(pl.col("offset").sum()))

print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Groups: {n_groups:,}. Column: 'offset'.")
for function, (rustylab_expr, polars_expr) in EXPR_FUNCTIONS.items():
    compare("expression (group_by)", function,
            lambda: grouped(rustylab_expr),
            lambda: grouped(polars_expr),
            RUNS)
```

    Number of runs: 100. Rows per call: 1,000,000. Groups: 1,000. Column: 'offset'.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 8901.42 µs (spread 10.9%).
    RustyLab ms per call: 8.90 ms.
    
    Polars function µs per call: 2492.95 µs (spread 5.9%).
    Polars function ms per call: 2.49 ms.
    
    RustyLab is 0.28x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 9155.35 µs (spread 10.1%).
    RustyLab ms per call: 9.16 ms.
    
    Polars function µs per call: 3345.33 µs (spread 5.5%).
    Polars function ms per call: 3.35 ms.
    
    RustyLab is 0.37x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 9180.89 µs (spread 6.3%).
    RustyLab ms per call: 9.18 ms.
    
    Polars function µs per call: 3343.86 µs (spread 4.7%).
    Polars function ms per call: 3.34 ms.
    
    RustyLab is 0.36x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 9678.46 µs (spread 3.8%).
    RustyLab ms per call: 9.68 ms.
    
    Polars function µs per call: 3354.26 µs (spread 6.5%).
    Polars function ms per call: 3.35 ms.
    
    RustyLab is 0.35x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 9349.81 µs (spread 4.5%).
    RustyLab ms per call: 9.35 ms.
    
    Polars function µs per call: 3252.47 µs (spread 3.2%).
    Polars function ms per call: 3.25 ms.
    
    RustyLab is 0.35x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 9106.49 µs (spread 3.8%).
    RustyLab ms per call: 9.11 ms.
    
    Polars function µs per call: 3491.68 µs (spread 5.1%).
    Polars function ms per call: 3.49 ms.
    
    RustyLab is 0.38x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 8895.58 µs (spread 2.8%).
    RustyLab ms per call: 8.90 ms.
    
    Polars function µs per call: 3490.67 µs (spread 3.0%).
    Polars function ms per call: 3.49 ms.
    
    RustyLab is 0.39x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 8409.51 µs (spread 8.8%).
    RustyLab ms per call: 8.41 ms.
    
    Polars function µs per call: 3348.42 µs (spread 3.4%).
    Polars function ms per call: 3.35 ms.
    
    RustyLab is 0.40x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 8667.90 µs (spread 4.8%).
    RustyLab ms per call: 8.67 ms.
    
    Polars function µs per call: 3222.90 µs (spread 3.8%).
    Polars function ms per call: 3.22 ms.
    
    RustyLab is 0.37x slower.



```python
#-----------------------------------------------------------------------------#
# ---- DESCRIPTIVE - EXPRESSION - GROUP SIZES - 1 MILLION ROWS (NOT IN THE OVERVIEW)
#-----------------------------------------------------------------------------#
RUNS = 5

# The plugin is called once per group, at a fixed cost of a few µs that Polars' own reductions
# do not pay. The same million rows cut into ever shorter groups shows where that cost stops
# being swamped by the fold: µs per group, for each side, and Polars' time over RustyLab's.
size_rows = []
for rows in (10, 100, 1_000, 10_000):
    n_groups = n // rows
    dg_size = df.select("offset").with_columns(g = pl.int_range(0, n, eager = True) // rows)

    def grouped_by_size(e):
        return dg_size.group_by("g").agg(e("offset")).select(pl.col("offset").sum())

    row = {"rows per group": rows, "groups": n_groups}
    for function, (rustylab_expr, polars_expr) in EXPR_FUNCTIONS.items():
        rustylab_fn = lambda: grouped_by_size(rustylab_expr)
        polars_fn = lambda: grouped_by_size(polars_expr)
        agree(rustylab_fn(), polars_fn())
        (rustylab_s, _), (polars_s, _) = time_sides([rustylab_fn, polars_fn], RUNS)
        row[f"{function} µs"] = rustylab_s / n_groups * 1e6
        row[f"{function} ratio"] = polars_s / rustylab_s
    size_rows.append(row)

print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Column: 'offset'.")
sizes = pl.DataFrame(size_rows)
with pl.Config(tbl_rows = -1, tbl_cols = -1, float_precision = 2):
    print("RustyLab µs per group:")
    print(sizes.select("rows per group", "groups", pl.col("^.* µs$").name.map(lambda c: c.removesuffix(" µs"))))
    print("Polars time over RustyLab's (above 1: RustyLab is quicker):")
    print(sizes.select("rows per group", "groups", pl.col("^.* ratio$").name.map(lambda c: c.removesuffix(" ratio"))))
```

    Number of runs: 5. Rows per call: 1,000,000. Column: 'offset'.
    RustyLab µs per group:
    shape: (4, 11)
    ┌──────────┬────────┬───────┬───────┬───────┬───────┬───────┬──────────┬────────┬───────┬───────┐
    │ rows per ┆ groups ┆ len   ┆ sum   ┆ mean  ┆ var   ┆ std   ┆ quantile ┆ median ┆ min   ┆ max   │
    │ group    ┆ ---    ┆ ---   ┆ ---   ┆ ---   ┆ ---   ┆ ---   ┆ ---      ┆ ---    ┆ ---   ┆ ---   │
    │ ---      ┆ i64    ┆ f64   ┆ f64   ┆ f64   ┆ f64   ┆ f64   ┆ f64      ┆ f64    ┆ f64   ┆ f64   │
    │ i64      ┆        ┆       ┆       ┆       ┆       ┆       ┆          ┆        ┆       ┆       │
    ╞══════════╪════════╪═══════╪═══════╪═══════╪═══════╪═══════╪══════════╪════════╪═══════╪═══════╡
    │ 10       ┆ 100000 ┆ 0.81  ┆ 0.80  ┆ 0.81  ┆ 0.85  ┆ 0.85  ┆ 0.84     ┆ 0.82   ┆ 0.80  ┆ 0.81  │
    │ 100      ┆ 10000  ┆ 1.57  ┆ 1.57  ┆ 1.62  ┆ 1.62  ┆ 1.76  ┆ 1.63     ┆ 1.56   ┆ 1.34  ┆ 1.58  │
    │ 1000     ┆ 1000   ┆ 6.58  ┆ 7.55  ┆ 6.35  ┆ 8.51  ┆ 7.38  ┆ 6.43     ┆ 6.72   ┆ 5.83  ┆ 8.42  │
    │ 10000    ┆ 100    ┆ 62.33 ┆ 67.88 ┆ 61.13 ┆ 57.76 ┆ 50.97 ┆ 61.08    ┆ 55.22  ┆ 51.03 ┆ 58.29 │
    └──────────┴────────┴───────┴───────┴───────┴───────┴───────┴──────────┴────────┴───────┴───────┘
    Polars time over RustyLab's (above 1: RustyLab is quicker):
    shape: (4, 11)
    ┌────────────────┬────────┬──────┬──────┬──────┬──────┬──────┬──────────┬────────┬──────┬──────┐
    │ rows per group ┆ groups ┆ len  ┆ sum  ┆ mean ┆ var  ┆ std  ┆ quantile ┆ median ┆ min  ┆ max  │
    │ ---            ┆ ---    ┆ ---  ┆ ---  ┆ ---  ┆ ---  ┆ ---  ┆ ---      ┆ ---    ┆ ---  ┆ ---  │
    │ i64            ┆ i64    ┆ f64  ┆ f64  ┆ f64  ┆ f64  ┆ f64  ┆ f64      ┆ f64    ┆ f64  ┆ f64  │
    ╞════════════════╪════════╪══════╪══════╪══════╪══════╪══════╪══════════╪════════╪══════╪══════╡
    │ 10             ┆ 100000 ┆ 0.05 ┆ 0.07 ┆ 0.08 ┆ 0.08 ┆ 0.08 ┆ 0.10     ┆ 0.10   ┆ 0.08 ┆ 0.08 │
    │ 100            ┆ 10000  ┆ 0.18 ┆ 0.24 ┆ 0.24 ┆ 0.23 ┆ 0.22 ┆ 0.27     ┆ 0.27   ┆ 0.28 ┆ 0.23 │
    │ 1000           ┆ 1000   ┆ 0.39 ┆ 0.42 ┆ 0.47 ┆ 0.36 ┆ 0.40 ┆ 0.47     ┆ 0.44   ┆ 0.51 ┆ 0.42 │
    │ 10000          ┆ 100    ┆ 0.23 ┆ 0.25 ┆ 0.30 ┆ 0.47 ┆ 0.56 ┆ 0.47     ┆ 0.53   ┆ 0.36 ┆ 0.31 │
    └────────────────┴────────┴──────┴──────┴──────┴──────┴──────┴──────────┴────────┴──────┴──────┘



```python
#-----------------------------------------------------------------------------#
# ---- ORDER STATISTICS - COLUMN KINDS - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100

# One column per route through the selection engine: the validity bitmap, several chunks, the
# dtypes cast to Float64, and the dtypes selected on their own integer keys. `omit` is what
# Polars does with a null, and on a column without nulls it costs nothing extra.
OMIT = {
    "quantile": lambda a: rl.quantile(a, Q, nan_policy = "omit"),
    "median":   lambda a: rl.median(a, nan_policy = "omit"),
    "min":      lambda a: rl.min(a, nan_policy = "omit"),
    "max":      lambda a: rl.max(a, nan_policy = "omit"),
}
kinds = {
    "10% nulls": df.select(pl.when(pl.col("int") % 10 == 0).then(None)
                             .otherwise(pl.col("offset")).alias("offset"))["offset"],
    "100 chunks": pl.concat([series.slice(i, n // 100) for i in range(0, n, n // 100)],
                            rechunk = False),
    "Float32": df["well"].cast(pl.Float32),
    "Int32": df["int"].cast(pl.Int32),
    "Int64": df["int"],
    "Int128": df["int"].cast(pl.Int128),
}

print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")
for kind, column in kinds.items():
    print(f"\n======== {kind} ========")
    for function in ORDER_FUNCTIONS:
        polars_fn = SERIES_FUNCTIONS[function][1]
        compare(f"kind: {kind}", function,
                lambda: OMIT[function](column),
                lambda: polars_fn(column),
                RUNS)

# A list holding integers past 2**53 is kept as exact pairs, a route of its own
big_ints = [2 ** 60 + i for i in range(n)]
print("\n======== List of integers past 2**53 ========")
for function in ORDER_FUNCTIONS:
    rustylab_fn, polars_fn = SERIES_FUNCTIONS[function]
    compare("kind: list past 2**53", function,
            lambda: rustylab_fn(big_ints),
            lambda: polars_fn(pl.Series(big_ints)),
            10)
```

    Number of runs: 100. Rows per call: 1,000,000.
    
    ======== 10% nulls ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2593.63 µs (spread 2.4%).
    RustyLab ms per call: 2.59 ms.
    
    Polars function µs per call: 4512.91 µs (spread 13.6%).
    Polars function ms per call: 4.51 ms.
    
    RustyLab is 1.74x quicker (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2422.51 µs (spread 6.4%).
    RustyLab ms per call: 2.42 ms.
    
    Polars function µs per call: 4453.50 µs (spread 2.9%).
    Polars function ms per call: 4.45 ms.
    
    RustyLab is 1.84x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 117.00 µs (spread 12.7%).
    RustyLab ms per call: 0.12 ms.
    
    Polars function µs per call: 194.89 µs (spread 2.6%).
    Polars function ms per call: 0.19 ms.
    
    RustyLab is 1.67x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 112.79 µs (spread 10.7%).
    RustyLab ms per call: 0.11 ms.
    
    Polars function µs per call: 196.36 µs (spread 2.6%).
    Polars function ms per call: 0.20 ms.
    
    RustyLab is 1.74x quicker (noisy: read with care).
    
    ======== 100 chunks ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2341.24 µs (spread 4.7%).
    RustyLab ms per call: 2.34 ms.
    
    Polars function µs per call: 4218.87 µs (spread 4.3%).
    Polars function ms per call: 4.22 ms.
    
    RustyLab is 1.80x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2291.54 µs (spread 4.3%).
    RustyLab ms per call: 2.29 ms.
    
    Polars function µs per call: 4142.20 µs (spread 3.6%).
    Polars function ms per call: 4.14 ms.
    
    RustyLab is 1.81x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 132.63 µs (spread 6.1%).
    RustyLab ms per call: 0.13 ms.
    
    Polars function µs per call: 136.07 µs (spread 0.6%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 1.03x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 138.27 µs (spread 6.6%).
    RustyLab ms per call: 0.14 ms.
    
    Polars function µs per call: 135.95 µs (spread 1.1%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.98x slower.
    
    ======== Float32 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2260.69 µs (spread 3.4%).
    RustyLab ms per call: 2.26 ms.
    
    Polars function µs per call: 1364.72 µs (spread 6.5%).
    Polars function ms per call: 1.36 ms.
    
    RustyLab is 0.60x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2087.62 µs (spread 6.3%).
    RustyLab ms per call: 2.09 ms.
    
    Polars function µs per call: 1870.19 µs (spread 0.6%).
    Polars function ms per call: 1.87 ms.
    
    RustyLab is 0.90x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 69.56 µs (spread 6.4%).
    RustyLab ms per call: 0.07 ms.
    
    Polars function µs per call: 67.49 µs (spread 3.7%).
    Polars function ms per call: 0.07 ms.
    
    RustyLab is 0.97x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 60.95 µs (spread 9.0%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 68.14 µs (spread 4.3%).
    Polars function ms per call: 0.07 ms.
    
    RustyLab is 1.12x quicker.
    
    ======== Int32 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 1986.62 µs (spread 3.7%).
    RustyLab ms per call: 1.99 ms.
    
    Polars function µs per call: 1145.16 µs (spread 3.0%).
    Polars function ms per call: 1.15 ms.
    
    RustyLab is 0.58x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1639.56 µs (spread 1.0%).
    RustyLab ms per call: 1.64 ms.
    
    Polars function µs per call: 1008.61 µs (spread 5.6%).
    Polars function ms per call: 1.01 ms.
    
    RustyLab is 0.62x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 43.65 µs (spread 18.5%).
    RustyLab ms per call: 0.04 ms.
    
    Polars function µs per call: 31.52 µs (spread 1.6%).
    Polars function ms per call: 0.03 ms.
    
    RustyLab is 0.72x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 37.47 µs (spread 24.3%).
    RustyLab ms per call: 0.04 ms.
    
    Polars function µs per call: 32.16 µs (spread 4.1%).
    Polars function ms per call: 0.03 ms.
    
    RustyLab is 0.86x slower (noisy: read with care).
    
    ======== Int64 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 1993.81 µs (spread 8.5%).
    RustyLab ms per call: 1.99 ms.
    
    Polars function µs per call: 1356.73 µs (spread 6.2%).
    Polars function ms per call: 1.36 ms.
    
    RustyLab is 0.68x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1683.16 µs (spread 0.7%).
    RustyLab ms per call: 1.68 ms.
    
    Polars function µs per call: 1252.23 µs (spread 2.6%).
    Polars function ms per call: 1.25 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 43.97 µs (spread 20.5%).
    RustyLab ms per call: 0.04 ms.
    
    Polars function µs per call: 86.47 µs (spread 6.3%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 1.97x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 45.64 µs (spread 15.9%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 90.38 µs (spread 5.4%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 1.98x quicker (noisy: read with care).
    
    ======== Int128 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3356.29 µs (spread 1.1%).
    RustyLab ms per call: 3.36 ms.
    
    Polars function µs per call: 2943.83 µs (spread 7.1%).
    Polars function ms per call: 2.94 ms.
    
    RustyLab is 0.88x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2781.83 µs (spread 5.6%).
    RustyLab ms per call: 2.78 ms.
    
    Polars function µs per call: 2829.28 µs (spread 6.1%).
    Polars function ms per call: 2.83 ms.
    
    RustyLab is 1.02x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 154.85 µs (spread 21.1%).
    RustyLab ms per call: 0.15 ms.
    
    Polars function µs per call: 345.05 µs (spread 5.7%).
    Polars function ms per call: 0.35 ms.
    
    RustyLab is 2.23x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 161.49 µs (spread 6.4%).
    RustyLab ms per call: 0.16 ms.
    
    Polars function µs per call: 379.34 µs (spread 3.7%).
    Polars function ms per call: 0.38 ms.
    
    RustyLab is 2.35x quicker.
    
    ======== List of integers past 2**53 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 18946.84 µs (spread 8.5%).
    RustyLab ms per call: 18.95 ms.
    
    Polars function µs per call: 10601.03 µs (spread 1.4%).
    Polars function ms per call: 10.60 ms.
    
    RustyLab is 0.56x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 18237.14 µs (spread 19.1%).
    RustyLab ms per call: 18.24 ms.
    
    Polars function µs per call: 10543.67 µs (spread 2.7%).
    Polars function ms per call: 10.54 ms.
    
    RustyLab is 0.58x slower (noisy: read with care).
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 15499.34 µs (spread 12.5%).
    RustyLab ms per call: 15.50 ms.
    
    Polars function µs per call: 9192.95 µs (spread 1.4%).
    Polars function ms per call: 9.19 ms.
    
    RustyLab is 0.59x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 15677.67 µs (spread 3.8%).
    RustyLab ms per call: 15.68 ms.
    
    Polars function µs per call: 9201.85 µs (spread 2.0%).
    Polars function ms per call: 9.20 ms.
    
    RustyLab is 0.59x slower.



```python
#-----------------------------------------------------------------------------#
# ---- ORDER STATISTICS - DATA SHAPES - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 20

# Selection time depends on the data in a way a fold does not. "sorted (flag set)" is the one
# case where Polars can read the answer without touching the values; the same values without
# the flag show what the arrangement alone is worth.
rng = np.random.default_rng(4)
base = rng.standard_normal(n)
ascending = np.sort(base)
shapes = {
    "random": pl.Series("v", base),
    "sorted": pl.Series("v", ascending),
    "sorted (flag set)": pl.Series("v", base).sort(),
    "reversed": pl.Series("v", ascending[::-1].copy()),
    "organ pipe": pl.Series("v", np.concatenate((ascending[::2], ascending[1::2][::-1]))),
    "few distinct": pl.Series("v", rng.integers(0, 8, n).astype(float)),
    "constant": pl.Series("v", np.full(n, 1.5)),
    "heavy tailed": pl.Series("v", rng.standard_cauchy(n)),
}

print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")
for shape, column in shapes.items():
    print(f"\n======== {shape} ========")
    for function in ORDER_FUNCTIONS:
        rustylab_fn, polars_fn = SERIES_FUNCTIONS[function]
        compare(f"shape: {shape}", function,
                lambda: rustylab_fn(column),
                lambda: polars_fn(column),
                RUNS)
```

    Number of runs: 20. Rows per call: 1,000,000.
    
    ======== random ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2291.59 µs (spread 6.1%).
    RustyLab ms per call: 2.29 ms.
    
    Polars function µs per call: 1482.21 µs (spread 6.5%).
    Polars function ms per call: 1.48 ms.
    
    RustyLab is 0.65x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2289.76 µs (spread 8.6%).
    RustyLab ms per call: 2.29 ms.
    
    Polars function µs per call: 2005.26 µs (spread 3.3%).
    Polars function ms per call: 2.01 ms.
    
    RustyLab is 0.88x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 75.16 µs (spread 23.0%).
    RustyLab ms per call: 0.08 ms.
    
    Polars function µs per call: 146.72 µs (spread 6.4%).
    Polars function ms per call: 0.15 ms.
    
    RustyLab is 1.95x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 95.57 µs (spread 100.2%).
    RustyLab ms per call: 0.10 ms.
    
    Polars function µs per call: 161.65 µs (spread 12.0%).
    Polars function ms per call: 0.16 ms.
    
    RustyLab is 1.69x quicker (noisy: read with care).
    
    ======== sorted ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2089.28 µs (spread 0.8%).
    RustyLab ms per call: 2.09 ms.
    
    Polars function µs per call: 1277.52 µs (spread 3.7%).
    Polars function ms per call: 1.28 ms.
    
    RustyLab is 0.61x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2007.89 µs (spread 2.0%).
    RustyLab ms per call: 2.01 ms.
    
    Polars function µs per call: 1892.40 µs (spread 1.3%).
    Polars function ms per call: 1.89 ms.
    
    RustyLab is 0.94x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 57.66 µs (spread 28.9%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 141.32 µs (spread 6.9%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.45x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 63.46 µs (spread 26.9%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 138.42 µs (spread 6.1%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.18x quicker (noisy: read with care).
    
    ======== sorted (flag set) ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 1.99 µs (spread 0.6%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.27 µs (spread 1.0%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.14x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1.90 µs (spread 7.6%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.18 µs (spread 8.7%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.09x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 1.76 µs (spread 2.1%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.13 µs (spread 2.9%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.07x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 1.75 µs (spread 0.7%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.13 µs (spread 0.6%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.08x slower.
    
    ======== reversed ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2808.63 µs (spread 4.1%).
    RustyLab ms per call: 2.81 ms.
    
    Polars function µs per call: 1945.73 µs (spread 4.0%).
    Polars function ms per call: 1.95 ms.
    
    RustyLab is 0.69x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2160.73 µs (spread 5.7%).
    RustyLab ms per call: 2.16 ms.
    
    Polars function µs per call: 2078.29 µs (spread 4.0%).
    Polars function ms per call: 2.08 ms.
    
    RustyLab is 0.96x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 69.53 µs (spread 25.1%).
    RustyLab ms per call: 0.07 ms.
    
    Polars function µs per call: 141.78 µs (spread 1.6%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.04x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 64.13 µs (spread 41.0%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 144.27 µs (spread 6.8%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.25x quicker (noisy: read with care).
    
    ======== organ pipe ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2884.87 µs (spread 6.5%).
    RustyLab ms per call: 2.88 ms.
    
    Polars function µs per call: 1889.44 µs (spread 2.5%).
    Polars function ms per call: 1.89 ms.
    
    RustyLab is 0.65x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3273.66 µs (spread 8.7%).
    RustyLab ms per call: 3.27 ms.
    
    Polars function µs per call: 3273.79 µs (spread 14.1%).
    Polars function ms per call: 3.27 ms.
    
    RustyLab is 1.00x quicker (noisy: read with care).
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 56.15 µs (spread 19.0%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 142.97 µs (spread 9.0%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.55x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 55.23 µs (spread 8.2%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 136.17 µs (spread 4.7%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.47x quicker.
    
    ======== few distinct ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2376.91 µs (spread 9.0%).
    RustyLab ms per call: 2.38 ms.
    
    Polars function µs per call: 1437.61 µs (spread 5.8%).
    Polars function ms per call: 1.44 ms.
    
    RustyLab is 0.60x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2458.65 µs (spread 3.8%).
    RustyLab ms per call: 2.46 ms.
    
    Polars function µs per call: 2216.50 µs (spread 4.6%).
    Polars function ms per call: 2.22 ms.
    
    RustyLab is 0.90x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 60.50 µs (spread 24.7%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 135.25 µs (spread 2.1%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.24x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 57.20 µs (spread 8.8%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 135.94 µs (spread 0.9%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.38x quicker.
    
    ======== constant ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2277.62 µs (spread 6.5%).
    RustyLab ms per call: 2.28 ms.
    
    Polars function µs per call: 2007.77 µs (spread 2.6%).
    Polars function ms per call: 2.01 ms.
    
    RustyLab is 0.88x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2151.37 µs (spread 9.9%).
    RustyLab ms per call: 2.15 ms.
    
    Polars function µs per call: 2475.44 µs (spread 4.0%).
    Polars function ms per call: 2.48 ms.
    
    RustyLab is 1.15x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 62.56 µs (spread 15.8%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 136.17 µs (spread 4.9%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.18x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 53.44 µs (spread 8.0%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 136.22 µs (spread 6.7%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.55x quicker.
    
    ======== heavy tailed ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2605.77 µs (spread 11.6%).
    RustyLab ms per call: 2.61 ms.
    
    Polars function µs per call: 1590.16 µs (spread 8.3%).
    Polars function ms per call: 1.59 ms.
    
    RustyLab is 0.61x slower (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2360.55 µs (spread 7.8%).
    RustyLab ms per call: 2.36 ms.
    
    Polars function µs per call: 2209.78 µs (spread 8.2%).
    Polars function ms per call: 2.21 ms.
    
    RustyLab is 0.94x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 63.15 µs (spread 22.2%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 134.92 µs (spread 3.2%).
    Polars function ms per call: 0.13 ms.
    
    RustyLab is 2.14x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 53.70 µs (spread 15.0%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 136.13 µs (spread 6.5%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 2.53x quicker (noisy: read with care).



```python
#-----------------------------------------------------------------------------#
# ---- ORDER STATISTICS - LEVELS PER CALL - 1 MILLION ROWS (NOT IN THE OVERVIEW)
#-----------------------------------------------------------------------------#
RUNS = 5

# Time against len(q). Polars takes one level per call, so its row is what a Polars user would
# write for many of them: sort once, which sets the flag that makes each level a lookup. NumPy
# takes a sequence directly. All routes must agree before any of them is timed.
offset_np = series.to_numpy()
offset_lf = lf.select("offset")

def polars_levels(qs):
    ordered = series.sort()
    return [ordered.quantile(q, interpolation = "linear") for q in qs]


level_rows = []
for m in (1, 10, 100, 1_000, 10_000):
    qs = np.linspace(0, 1, m + 2)[1:-1].tolist()
    eager = rl.quantile(series, qs)
    for other in (rl.quantile(offset_lf, qs)["offset"].to_list(),
                  polars_levels(qs),
                  np.quantile(offset_np, qs).tolist()):
        assert all(math.isclose(x, y, rel_tol = 1e-6) for x, y in zip(eager, other))
    times = time_sides([lambda: rl.quantile(series, qs),
                        lambda: rl.quantile(offset_lf, qs),
                        lambda: polars_levels(qs),
                        lambda: np.quantile(offset_np, qs)], RUNS)
    level_rows.append({
        "levels": m,
        "rustylab_series_ms": times[0][0] * 1_000,
        "rustylab_lazy_ms": times[1][0] * 1_000,
        "polars_sort_ms": times[2][0] * 1_000,
        "numpy_ms": times[3][0] * 1_000,
        "max spread": max(spread for _, spread in times),
    })

print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Column: 'offset'.")
with pl.Config(tbl_rows = -1, float_precision = 2):
    print(pl.DataFrame(level_rows))
```

    Number of runs: 5. Rows per call: 1,000,000. Column: 'offset'.
    shape: (5, 6)
    ┌────────┬────────────────────┬──────────────────┬────────────────┬──────────┬────────────┐
    │ levels ┆ rustylab_series_ms ┆ rustylab_lazy_ms ┆ polars_sort_ms ┆ numpy_ms ┆ max spread │
    │ ---    ┆ ---                ┆ ---              ┆ ---            ┆ ---      ┆ ---        │
    │ i64    ┆ f64                ┆ f64              ┆ f64            ┆ f64      ┆ f64        │
    ╞════════╪════════════════════╪══════════════════╪════════════════╪══════════╪════════════╡
    │ 1      ┆ 2.20               ┆ 3.56             ┆ 4.57           ┆ 9.56     ┆ 0.11       │
    │ 10     ┆ 3.99               ┆ 4.97             ┆ 4.56           ┆ 19.38    ┆ 0.13       │
    │ 100    ┆ 5.71               ┆ 5.37             ┆ 4.18           ┆ 31.07    ┆ 0.24       │
    │ 1000   ┆ 5.05               ┆ 5.79             ┆ 4.84           ┆ 43.46    ┆ 0.09       │
    │ 10000  ┆ 7.02               ┆ 8.21             ┆ 7.87           ┆ 58.75    ┆ 0.15       │
    └────────┴────────────────────┴──────────────────┴────────────────┴──────────┴────────────┘



```python
#-----------------------------------------------------------------------------#
# ---- ORDER STATISTICS - QUERY PASSES - 20 MILLION ROWS (NOT IN THE OVERVIEW)
#-----------------------------------------------------------------------------#
big_n = 20_000_000

class CountingLazyFrame:
    """Hands `rl.quantile` the LazyFrame it expects and counts how often the query runs."""
    def __init__(self, lazy):
        self._ldf = lazy._ldf
        self.lazy = lazy
        self.passes = 0

    def limit(self, rows):
        return self.lazy.limit(rows)

    def collect_batches(self, **kwargs):
        self.passes += 1
        return self.lazy.collect_batches(**kwargs)

# Each pass re-runs the whole query, so on a real scan the passes are the number that matters:
# these sources are in memory, which makes the seconds a lower bound.
rng = np.random.default_rng(5)
sources = {
    "normal f64": rng.standard_normal(big_n),
    "prices in [100; 200)": rng.uniform(100.0, 200.0, big_n),
    "ns timestamps, 1 year": 1_700_000_000_000_000_000 + rng.integers(0, 31_536_000_000_000_000, big_n),
    "row numbers": np.arange(big_n, dtype = np.int64),
    "small integers": rng.integers(0, 1_000, big_n),
}

pass_rows = []
for source, column in sources.items():
    big_lf = pl.DataFrame({"v": column}).lazy()
    for m in (1, 99, 1_000):
        qs = np.linspace(0, 1, m + 2)[1:-1].tolist()
        counted = CountingLazyFrame(big_lf)
        seconds = timeit(lambda: rl.quantile(counted, qs), number = 1)
        pass_rows.append({"source": source, "levels": m, "passes": counted.passes, "seconds": seconds})

print(f"Rows per call: {big_n:,}.")
with pl.Config(tbl_rows = -1, float_precision = 3, tbl_width_chars = 80, fmt_str_lengths = 30):
    print(pl.DataFrame(pass_rows))
```

    Rows per call: 20,000,000.
    shape: (15, 4)
    ┌───────────────────────┬────────┬────────┬─────────┐
    │ source                ┆ levels ┆ passes ┆ seconds │
    │ ---                   ┆ ---    ┆ ---    ┆ ---     │
    │ str                   ┆ i64    ┆ i64    ┆ f64     │
    ╞═══════════════════════╪════════╪════════╪═════════╡
    │ normal f64            ┆ 1      ┆ 2      ┆ 0.182   │
    │ normal f64            ┆ 99     ┆ 3      ┆ 1.082   │
    │ normal f64            ┆ 1000   ┆ 3      ┆ 1.325   │
    │ prices in [100; 200)  ┆ 1      ┆ 2      ┆ 0.197   │
    │ prices in [100; 200)  ┆ 99     ┆ 3      ┆ 0.544   │
    │ prices in [100; 200)  ┆ 1000   ┆ 3      ┆ 0.661   │
    │ ns timestamps, 1 year ┆ 1      ┆ 2      ┆ 0.148   │
    │ ns timestamps, 1 year ┆ 99     ┆ 3      ┆ 1.153   │
    │ ns timestamps, 1 year ┆ 1000   ┆ 3      ┆ 1.327   │
    │ row numbers           ┆ 1      ┆ 3      ┆ 0.124   │
    │ row numbers           ┆ 99     ┆ 3      ┆ 0.264   │
    │ row numbers           ┆ 1000   ┆ 3      ┆ 0.427   │
    │ small integers        ┆ 1      ┆ 2      ┆ 0.099   │
    │ small integers        ┆ 99     ┆ 2      ┆ 0.108   │
    │ small integers        ┆ 1000   ┆ 2      ┆ 0.097   │
    └───────────────────────┴────────┴────────┴─────────┘



```python
#-----------------------------------------------------------------------------#
# ---- ORDER STATISTICS - PEAK MEMORY - ABOUT 21 MILLION ROWS (NOT IN THE OVERVIEW)
#-----------------------------------------------------------------------------#
# Each measurement gets a process of its own, and the column is built in small chunks so that
# building it leaves no peak of its own to hide the one being measured. The peak is `VmHWM`
# rather than `ru_maxrss`, which a child inherits from this much larger notebook process and
# which would then not move at all. Linux only.
MEMORY_SCRIPT = textwrap.dedent("""
    import numpy as np
    import polars as pl
    from rustylab import stats as rl

    def peak_kib():
        with open("/proc/self/status") as status:
            return next(int(line.split()[1]) for line in status if line.startswith("VmHWM"))

    rng = np.random.default_rng(6)
    s = pl.concat([pl.Series("v", rng.standard_normal(1 << 20)) for _ in range(20)],
                  rechunk = False)
    frame = s.to_frame()
    lazy = frame.lazy()

    before = peak_kib()
    CALL
    print((peak_kib() - before) / 1024)
""")

memory_calls = {
    "rustylab median, LazyFrame": "rl.median(lazy)",
    "rustylab median, Series": "rl.median(s)",
    "polars median, streaming": 'lazy.select(pl.col("v").median()).collect(engine = "streaming")',
    "polars median, in-memory": "s.median()",
    "numpy median": "np.median(s.to_numpy())",
}

memory_rows = []
for label, call in memory_calls.items():
    done = subprocess.run([sys.executable, "-c", MEMORY_SCRIPT.replace("CALL", call)],
                          capture_output = True, text = True, check = True)
    memory_rows.append({"call": label, "peak_rise_mib": float(done.stdout)})

print(f"Rows: {20 * (1 << 20):,}, which is {20 * 8} MiB of Float64.")
with pl.Config(tbl_rows = -1, float_precision = 1, tbl_width_chars = 80, fmt_str_lengths = 30):
    print(pl.DataFrame(memory_rows))
```

    Rows: 20,971,520, which is 160 MiB of Float64.
    shape: (5, 2)
    ┌────────────────────────────┬───────────────┐
    │ call                       ┆ peak_rise_mib │
    │ ---                        ┆ ---           │
    │ str                        ┆ f64           │
    ╞════════════════════════════╪═══════════════╡
    │ rustylab median, LazyFrame ┆ 47.4          │
    │ rustylab median, Series    ┆ 164.7         │
    │ polars median, streaming   ┆ 172.2         │
    │ polars median, in-memory   ┆ 163.0         │
    │ numpy median               ┆ 321.2         │
    └────────────────────────────┴───────────────┘



```python
#-----------------------------------------------------------------------------#
# ---- ACCURACY - AGAINST EXACT RATIONAL ARITHMETIC (NOT TIMED)
#-----------------------------------------------------------------------------#
# What the time above buys. Errors are in units in the last place of the exact answer,
# computed with `fractions.Fraction`. NumPy is shown as well, as a two-pass reference.
def ulps(x, exact):
    exact = float(exact)
    return abs(x - exact) / math.ulp(exact)

accuracy_rows = []
for column in ("well", "offset"):
    s = df[column]
    a = s.to_numpy()
    exact_sum = sum(map(Fraction, s.to_list()))
    exact_mean = exact_sum / n
    exact_var = (sum(Fraction(x) ** 2 for x in s.to_list()) - exact_sum * exact_mean) / (n - DDOF)

    for function, rustylab_v, polars_v, numpy_v, exact in (
        ("sum",  rl.sum(s),               s.sum(),               np.sum(a),               exact_sum),
        ("mean", rl.mean(s),              s.mean(),              np.mean(a),              exact_mean),
        ("var",  rl.var(s, ddof = DDOF),  s.var(ddof = DDOF),    np.var(a, ddof = DDOF),  exact_var),
    ):
        accuracy_rows.append({
            "column": column,
            "function": function,
            "rustylab_ulps": ulps(rustylab_v, exact),
            "polars_ulps": ulps(polars_v, exact),
            "numpy_ulps": ulps(numpy_v, exact),
        })

with pl.Config(tbl_rows = -1, float_precision = 0):
    print(pl.DataFrame(accuracy_rows))
```

    shape: (6, 5)
    ┌────────┬──────────┬───────────────┬─────────────┬────────────┐
    │ column ┆ function ┆ rustylab_ulps ┆ polars_ulps ┆ numpy_ulps │
    │ ---    ┆ ---      ┆ ---           ┆ ---         ┆ ---        │
    │ str    ┆ str      ┆ f64           ┆ f64         ┆ f64        │
    ╞════════╪══════════╪═══════════════╪═════════════╪════════════╡
    │ well   ┆ sum      ┆ 0             ┆ 3           ┆ 3          │
    │ well   ┆ mean     ┆ 0             ┆ 3           ┆ 3          │
    │ well   ┆ var      ┆ 0             ┆ 5           ┆ 1          │
    │ offset ┆ sum      ┆ 0             ┆ 1           ┆ 1          │
    │ offset ┆ mean     ┆ 0             ┆ 0           ┆ 0          │
    │ offset ┆ var      ┆ 0             ┆ 9289549     ┆ 28         │
    └────────┴──────────┴───────────────┴─────────────┴────────────┘



```python
#-----------------------------------------------------------------------------#
# ---- ACCURACY - ORDER STATISTICS (NOT TIMED)
#-----------------------------------------------------------------------------#
# Three tests of the same claim, in increasing order of difficulty: real columns, pairs chosen
# so the interpolation nearly cancels, and inputs at the edges of the f64 line.
def exact_quantile(ordered, q):
    h = q * (len(ordered) - 1)
    lo = math.floor(h)
    frac = Fraction(h - lo)
    if frac == 0:
        return Fraction(ordered[lo])
    return Fraction(ordered[lo]) + frac * (Fraction(ordered[lo + 1]) - Fraction(ordered[lo]))

quantile_rows = []
for column in ("well", "offset"):
    s = df[column]
    a = s.to_numpy()
    ordered = sorted(s.to_list())
    for q in (0.001, 0.25, 0.5, Q, 0.999):
        exact = exact_quantile(ordered, q)
        quantile_rows.append({
            "column": column,
            "q": str(q),
            "rustylab_ulps": ulps(rl.quantile(s, q), exact),
            "polars_ulps": ulps(s.quantile(q, interpolation = "linear"), exact),
            "numpy_ulps": ulps(float(np.quantile(a, q)), exact),
        })

with pl.Config(tbl_rows = -1, float_precision = 1):
    print(pl.DataFrame(quantile_rows))

# Two observations of opposite sign, chosen so that the result nearly cancels to zero
trials = 20_000
generator = random.Random(7)
misrounded = {"rustylab": 0, "polars": 0, "numpy": 0}
worst = {"rustylab": 0.0, "polars": 0.0, "numpy": 0.0}
for _ in range(trials):
    q = generator.uniform(0.1, 0.9)
    hi = generator.uniform(1.0, 2.0)
    lo = -q * hi / (1.0 - q)
    exact = Fraction(lo) + Fraction(q) * (Fraction(hi) - Fraction(lo))
    pair = pl.Series([lo, hi])
    for library, value in (("rustylab", rl.quantile(pair, q)),
                           ("polars", pair.quantile(q, interpolation = "linear")),
                           ("numpy", float(np.quantile([lo, hi], q)))):
        error = ulps(value, exact)
        misrounded[library] += error != 0
        worst[library] = max(worst[library], error)

print(f"\nNear-cancelling pairs: {trials:,}.")
with pl.Config(tbl_rows = -1, float_precision = 1):
    print(pl.DataFrame({
        "library": list(misrounded),
        "misrounded": list(misrounded.values()),
        "worst_ulps": list(worst.values()),
    }))

# The edges. `exact` is written out rather than computed, because an infinity has no Fraction.
inf = math.inf
edge_cases = [
    ("no overflow between neighbours", [-1e308, 1e308], 0.5, 0.0),
    ("no overflow, wider apart", [-1.5e308, 1.7e308], 0.25, float(Fraction(-1.5e308) + (Fraction(1.7e308) - Fraction(-1.5e308)) / 4)),
    ("towards an infinity", [1.0, inf], 0.5, inf),
    ("from an infinity", [-inf, 1.0], 0.5, -inf),
    ("between equal infinities", [1.0, inf, inf, inf], 0.5, inf),
]
edge_rows = []
with np.errstate(all = "ignore"):
    for case, a, q, exact in edge_cases:
        pair = pl.Series(a)
        edge_rows.append({
            "case": case,
            "exact": exact,
            "rustylab": rl.quantile(pair, q),
            "polars": pair.quantile(q, interpolation = "linear"),
            "numpy": float(np.quantile(a, q)),
        })

print()
with pl.Config(tbl_rows = -1, tbl_width_chars = 100, fmt_str_lengths = 32):
    print(pl.DataFrame(edge_rows))
```

    shape: (10, 5)
    ┌────────┬───────┬───────────────┬─────────────┬────────────┐
    │ column ┆ q     ┆ rustylab_ulps ┆ polars_ulps ┆ numpy_ulps │
    │ ---    ┆ ---   ┆ ---           ┆ ---         ┆ ---        │
    │ str    ┆ str   ┆ f64           ┆ f64         ┆ f64        │
    ╞════════╪═══════╪═══════════════╪═════════════╪════════════╡
    │ well   ┆ 0.001 ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ well   ┆ 0.25  ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ well   ┆ 0.5   ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ well   ┆ 0.9   ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ well   ┆ 0.999 ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ offset ┆ 0.001 ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ offset ┆ 0.25  ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ offset ┆ 0.5   ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ offset ┆ 0.9   ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    │ offset ┆ 0.999 ┆ 0.0           ┆ 0.0         ┆ 0.0        │
    └────────┴───────┴───────────────┴─────────────┴────────────┘
    
    Near-cancelling pairs: 20,000.
    shape: (3, 3)
    ┌──────────┬────────────┬────────────┐
    │ library  ┆ misrounded ┆ worst_ulps │
    │ ---      ┆ ---        ┆ ---        │
    │ str      ┆ i64        ┆ f64        │
    ╞══════════╪════════════╪════════════╡
    │ rustylab ┆ 0          ┆ 0.0        │
    │ polars   ┆ 20000      ┆ 5.9e20     │
    │ numpy    ┆ 20000      ┆ 1.5e20     │
    └──────────┴────────────┴────────────┘
    
    shape: (5, 5)
    ┌────────────────────────────────┬─────────────┬─────────────┬────────┬───────┐
    │ case                           ┆ exact       ┆ rustylab    ┆ polars ┆ numpy │
    │ ---                            ┆ ---         ┆ ---         ┆ ---    ┆ ---   │
    │ str                            ┆ f64         ┆ f64         ┆ f64    ┆ f64   │
    ╞════════════════════════════════╪═════════════╪═════════════╪════════╪═══════╡
    │ no overflow between neighbours ┆ 0.0         ┆ 0.0         ┆ inf    ┆ -inf  │
    │ no overflow, wider apart       ┆ -7.0000e307 ┆ -7.0000e307 ┆ inf    ┆ inf   │
    │ towards an infinity            ┆ inf         ┆ inf         ┆ inf    ┆ NaN   │
    │ from an infinity               ┆ -inf        ┆ -inf        ┆ NaN    ┆ -inf  │
    │ between equal infinities       ┆ inf         ┆ inf         ┆ inf    ┆ NaN   │
    └────────────────────────────────┴─────────────┴─────────────┴────────┴───────┘



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - BY INPUT
#-----------------------------------------------------------------------------#
with pl.Config(tbl_rows = -1, float_precision = 2):
    print(pl.DataFrame(benchmark_rows)
            .group_by("input", maintain_order = True)
            .agg(
                pl.col("rustylab_ms").sum().alias("rustylab_ms (total)"),
                pl.col("polars_ms").sum().alias("polars_ms (total)"),
                pl.col("ratio").median().alias("median ratio"),
                (pl.col("spread") > NOISY).sum().alias("noisy tests"),
            ))
```

    shape: (25, 5)
    ┌───────────────────────────┬─────────────────────┬───────────────────┬──────────────┬─────────────┐
    │ input                     ┆ rustylab_ms (total) ┆ polars_ms (total) ┆ median ratio ┆ noisy tests │
    │ ---                       ┆ ---                 ┆ ---               ┆ ---          ┆ ---         │
    │ str                       ┆ f64                 ┆ f64               ┆ f64          ┆ u32         │
    ╞═══════════════════════════╪═════════════════════╪═══════════════════╪══════════════╪═════════════╡
    │ overhead                  ┆ 0.00                ┆ 0.00              ┆ 5.80         ┆ 1           │
    │ list                      ┆ 166.18              ┆ 123.46            ┆ 0.73         ┆ 0           │
    │ series                    ┆ 7.42                ┆ 5.03              ┆ 0.69         ┆ 6           │
    │ dataframe                 ┆ 14.37               ┆ 10.66             ┆ 0.83         ┆ 7           │
    │ lazyframe                 ┆ 20.62               ┆ 10.77             ┆ 0.34         ┆ 5           │
    │ lazyframe (streaming)     ┆ 21.07               ┆ 28.13             ┆ 0.54         ┆ 3           │
    │ wide dataframe            ┆ 90.66               ┆ 52.15             ┆ 0.75         ┆ 0           │
    │ wide lazyframe            ┆ 380.20              ┆ 18317.01          ┆ 0.56         ┆ 0           │
    │ (streaming)               ┆                     ┆                   ┆              ┆             │
    │ expression (select)       ┆ 16.68               ┆ 10.76             ┆ 0.55         ┆ 4           │
    │ expression (group_by)     ┆ 81.35               ┆ 29.34             ┆ 0.37         ┆ 2           │
    │ kind: 10% nulls           ┆ 5.25                ┆ 9.36              ┆ 1.74         ┆ 3           │
    │ kind: 100 chunks          ┆ 4.90                ┆ 8.63              ┆ 1.41         ┆ 0           │
    │ kind: Float32             ┆ 4.48                ┆ 3.37              ┆ 0.93         ┆ 0           │
    │ kind: Int32               ┆ 3.71                ┆ 2.22              ┆ 0.67         ┆ 2           │
    │ kind: Int64               ┆ 3.77                ┆ 2.79              ┆ 1.36         ┆ 2           │
    │ kind: Int128              ┆ 6.45                ┆ 6.50              ┆ 1.62         ┆ 1           │
    │ kind: list past 2**53     ┆ 68.36               ┆ 39.54             ┆ 0.58         ┆ 2           │
    │ shape: random             ┆ 4.75                ┆ 3.80              ┆ 1.28         ┆ 2           │
    │ shape: sorted             ┆ 4.22                ┆ 3.45              ┆ 1.56         ┆ 2           │
    │ shape: sorted (flag set)  ┆ 0.01                ┆ 0.00              ┆ 0.08         ┆ 0           │
    │ shape: reversed           ┆ 5.10                ┆ 4.31              ┆ 1.50         ┆ 2           │
    │ shape: organ pipe         ┆ 6.27                ┆ 5.44              ┆ 1.73         ┆ 2           │
    │ shape: few distinct       ┆ 4.95                ┆ 3.93              ┆ 1.57         ┆ 1           │
    │ shape: constant           ┆ 4.54                ┆ 4.76              ┆ 1.66         ┆ 1           │
    │ shape: heavy tailed       ┆ 5.08                ┆ 4.07              ┆ 1.54         ┆ 3           │
    └───────────────────────────┴─────────────────────┴───────────────────┴──────────────┴─────────────┘



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - BY FUNCTION
#-----------------------------------------------------------------------------#
with pl.Config(tbl_rows = -1, float_precision = 2):
    print(pl.DataFrame(benchmark_rows)
            .group_by("function", maintain_order = True)
            .agg(
                pl.len().alias("tests"),
                pl.col("rustylab_ms").sum().alias("rustylab_ms (total)"),
                pl.col("polars_ms").sum().alias("polars_ms (total)"),
                pl.col("ratio").median().alias("median ratio"),
                (pl.col("spread") > NOISY).sum().alias("noisy tests"),
            ))
```

    shape: (9, 6)
    ┌──────────┬───────┬─────────────────────┬───────────────────┬──────────────┬─────────────┐
    │ function ┆ tests ┆ rustylab_ms (total) ┆ polars_ms (total) ┆ median ratio ┆ noisy tests │
    │ ---      ┆ ---   ┆ ---                 ┆ ---               ┆ ---          ┆ ---         │
    │ str      ┆ u32   ┆ f64                 ┆ f64               ┆ f64          ┆ u32         │
    ╞══════════╪═══════╪═════════════════════╪═══════════════════╪══════════════╪═════════════╡
    │ mean     ┆ 10    ┆ 74.82               ┆ 37.36             ┆ 0.38         ┆ 4           │
    │ len      ┆ 9     ┆ 45.45               ┆ 28.37             ┆ 0.60         ┆ 6           │
    │ sum      ┆ 9     ┆ 75.19               ┆ 37.73             ┆ 0.37         ┆ 6           │
    │ var      ┆ 9     ┆ 94.91               ┆ 40.95             ┆ 0.36         ┆ 3           │
    │ std      ┆ 9     ┆ 94.19               ┆ 41.16             ┆ 0.36         ┆ 2           │
    │ quantile ┆ 24    ┆ 192.53              ┆ 18100.50          ┆ 0.68         ┆ 4           │
    │ median   ┆ 24    ┆ 195.36              ┆ 303.58            ┆ 0.92         ┆ 3           │
    │ min      ┆ 24    ┆ 78.71               ┆ 50.10             ┆ 1.00         ┆ 14          │
    │ max      ┆ 24    ┆ 79.24               ┆ 49.71             ┆ 1.05         ┆ 9           │
    └──────────┴───────┴─────────────────────┴───────────────────┴──────────────┴─────────────┘



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - OVERVIEW
#-----------------------------------------------------------------------------#
ratio = float(np.exp(np.mean(np.log(benchmark_results))))
if ratio < 1:
    print(f"On average, RustyLab is {ratio:.2f}x slower than alternative module(s).")
else:
    print(f"On average, RustyLab is {ratio:.2f}x quicker than alternative module(s).")

n_total = len(benchmark_results)
n_slower = sum(r < 1 for r in benchmark_results)
print(f"RustyLab was slower in {n_slower} out of {n_total} individual tests ({n_slower/n_total:.1%}).")

n_noisy = sum(row["spread"] > NOISY for row in benchmark_rows)
print(f"{n_noisy} of {n_total} tests had a spread above {NOISY:.0%} on one side or both; "
      f"their ratios are the least reliable.")
```

    On average, RustyLab is 0.75x slower than alternative module(s).
    RustyLab was slower in 103 out of 142 individual tests (72.5%).
    51 of 142 tests had a spread above 10% on one side or both; their ratios are the least reliable.

