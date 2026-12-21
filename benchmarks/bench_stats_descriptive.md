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
    Polars version: 1.44.2
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 21 December 2026 (15:12:59) (Timezone: GMT)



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
    
    RustyLab µs per call: 0.43 µs (spread 6.0%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 2.64 µs (spread 7.7%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 6.08x quicker.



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
    
    RustyLab µs per call: 20501.55 µs (spread 11.4%).
    RustyLab ms per call: 20.50 ms.
    
    Polars function µs per call: 15574.60 µs (spread 6.7%).
    Polars function ms per call: 15.57 ms.
    
    RustyLab is 0.76x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 19173.15 µs (spread 5.1%).
    RustyLab ms per call: 19.17 ms.
    
    Polars function µs per call: 13938.84 µs (spread 1.8%).
    Polars function ms per call: 13.94 ms.
    
    RustyLab is 0.73x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 19216.30 µs (spread 1.5%).
    RustyLab ms per call: 19.22 ms.
    
    Polars function µs per call: 13811.57 µs (spread 4.2%).
    Polars function ms per call: 13.81 ms.
    
    RustyLab is 0.72x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 19610.79 µs (spread 4.1%).
    RustyLab ms per call: 19.61 ms.
    
    Polars function µs per call: 14420.41 µs (spread 3.2%).
    Polars function ms per call: 14.42 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 19609.39 µs (spread 2.9%).
    RustyLab ms per call: 19.61 ms.
    
    Polars function µs per call: 13817.92 µs (spread 6.8%).
    Polars function ms per call: 13.82 ms.
    
    RustyLab is 0.70x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 20984.06 µs (spread 3.4%).
    RustyLab ms per call: 20.98 ms.
    
    Polars function µs per call: 15777.71 µs (spread 3.4%).
    Polars function ms per call: 15.78 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 20896.59 µs (spread 6.0%).
    RustyLab ms per call: 20.90 ms.
    
    Polars function µs per call: 16618.22 µs (spread 3.0%).
    Polars function ms per call: 16.62 ms.
    
    RustyLab is 0.80x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 18451.49 µs (spread 0.8%).
    RustyLab ms per call: 18.45 ms.
    
    Polars function µs per call: 13902.37 µs (spread 3.2%).
    Polars function ms per call: 13.90 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 18439.30 µs (spread 2.1%).
    RustyLab ms per call: 18.44 ms.
    
    Polars function µs per call: 13812.97 µs (spread 2.5%).
    Polars function ms per call: 13.81 ms.
    
    RustyLab is 0.75x slower.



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
    
    RustyLab µs per call: 0.94 µs (spread 21.8%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.07 µs (spread 27.5%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.08x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 564.41 µs (spread 4.5%).
    RustyLab ms per call: 0.56 ms.
    
    Polars function µs per call: 101.90 µs (spread 7.1%).
    Polars function ms per call: 0.10 ms.
    
    RustyLab is 0.18x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 572.04 µs (spread 21.7%).
    RustyLab ms per call: 0.57 ms.
    
    Polars function µs per call: 97.86 µs (spread 46.9%).
    Polars function ms per call: 0.10 ms.
    
    RustyLab is 0.17x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 730.87 µs (spread 21.3%).
    RustyLab ms per call: 0.73 ms.
    
    Polars function µs per call: 410.58 µs (spread 9.1%).
    Polars function ms per call: 0.41 ms.
    
    RustyLab is 0.56x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 731.90 µs (spread 10.5%).
    RustyLab ms per call: 0.73 ms.
    
    Polars function µs per call: 401.05 µs (spread 2.6%).
    Polars function ms per call: 0.40 ms.
    
    RustyLab is 0.55x slower (noisy: read with care).
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2356.78 µs (spread 3.3%).
    RustyLab ms per call: 2.36 ms.
    
    Polars function µs per call: 1461.44 µs (spread 3.6%).
    Polars function ms per call: 1.46 ms.
    
    RustyLab is 0.62x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2144.90 µs (spread 2.8%).
    RustyLab ms per call: 2.14 ms.
    
    Polars function µs per call: 2093.66 µs (spread 5.3%).
    Polars function ms per call: 2.09 ms.
    
    RustyLab is 0.98x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 58.95 µs (spread 36.5%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 89.08 µs (spread 4.1%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 1.51x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 53.59 µs (spread 16.7%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 88.10 µs (spread 3.6%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 1.64x quicker (noisy: read with care).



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
    
    RustyLab µs per call: 18.33 µs (spread 33.2%).
    RustyLab ms per call: 0.02 ms.
    
    Polars function µs per call: 60.85 µs (spread 8.5%).
    Polars function ms per call: 0.06 ms.
    
    RustyLab is 3.32x quicker (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1175.90 µs (spread 4.8%).
    RustyLab ms per call: 1.18 ms.
    
    Polars function µs per call: 530.91 µs (spread 17.1%).
    Polars function ms per call: 0.53 ms.
    
    RustyLab is 0.45x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 977.97 µs (spread 15.2%).
    RustyLab ms per call: 0.98 ms.
    
    Polars function µs per call: 424.87 µs (spread 9.1%).
    Polars function ms per call: 0.42 ms.
    
    RustyLab is 0.43x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2506.22 µs (spread 19.9%).
    RustyLab ms per call: 2.51 ms.
    
    Polars function µs per call: 722.05 µs (spread 15.0%).
    Polars function ms per call: 0.72 ms.
    
    RustyLab is 0.29x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2177.57 µs (spread 5.5%).
    RustyLab ms per call: 2.18 ms.
    
    Polars function µs per call: 691.95 µs (spread 6.5%).
    Polars function ms per call: 0.69 ms.
    
    RustyLab is 0.32x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3805.17 µs (spread 7.3%).
    RustyLab ms per call: 3.81 ms.
    
    Polars function µs per call: 3781.40 µs (spread 8.0%).
    Polars function ms per call: 3.78 ms.
    
    RustyLab is 0.99x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3439.11 µs (spread 6.7%).
    RustyLab ms per call: 3.44 ms.
    
    Polars function µs per call: 4062.20 µs (spread 9.9%).
    Polars function ms per call: 4.06 ms.
    
    RustyLab is 1.18x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 446.28 µs (spread 13.5%).
    RustyLab ms per call: 0.45 ms.
    
    Polars function µs per call: 426.34 µs (spread 18.6%).
    Polars function ms per call: 0.43 ms.
    
    RustyLab is 0.96x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 486.73 µs (spread 25.9%).
    RustyLab ms per call: 0.49 ms.
    
    Polars function µs per call: 423.16 µs (spread 12.2%).
    Polars function ms per call: 0.42 ms.
    
    RustyLab is 0.87x slower (noisy: read with care).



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
    
    RustyLab µs per call: 197.23 µs (spread 9.0%).
    RustyLab ms per call: 0.20 ms.
    
    Polars function µs per call: 66.89 µs (spread 17.9%).
    Polars function ms per call: 0.07 ms.
    
    RustyLab is 0.34x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1739.95 µs (spread 8.7%).
    RustyLab ms per call: 1.74 ms.
    
    Polars function µs per call: 503.63 µs (spread 17.5%).
    Polars function ms per call: 0.50 ms.
    
    RustyLab is 0.29x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1544.38 µs (spread 10.0%).
    RustyLab ms per call: 1.54 ms.
    
    Polars function µs per call: 476.19 µs (spread 20.4%).
    Polars function ms per call: 0.48 ms.
    
    RustyLab is 0.31x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2671.61 µs (spread 7.7%).
    RustyLab ms per call: 2.67 ms.
    
    Polars function µs per call: 683.29 µs (spread 15.0%).
    Polars function ms per call: 0.68 ms.
    
    RustyLab is 0.26x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2626.95 µs (spread 2.5%).
    RustyLab ms per call: 2.63 ms.
    
    Polars function µs per call: 747.96 µs (spread 28.7%).
    Polars function ms per call: 0.75 ms.
    
    RustyLab is 0.28x slower (noisy: read with care).
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 5123.97 µs (spread 8.1%).
    RustyLab ms per call: 5.12 ms.
    
    Polars function µs per call: 3748.14 µs (spread 6.4%).
    Polars function ms per call: 3.75 ms.
    
    RustyLab is 0.73x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 5184.05 µs (spread 1.8%).
    RustyLab ms per call: 5.18 ms.
    
    Polars function µs per call: 4225.47 µs (spread 7.4%).
    Polars function ms per call: 4.23 ms.
    
    RustyLab is 0.82x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 1083.34 µs (spread 5.9%).
    RustyLab ms per call: 1.08 ms.
    
    Polars function µs per call: 583.77 µs (spread 6.4%).
    Polars function ms per call: 0.58 ms.
    
    RustyLab is 0.54x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 921.19 µs (spread 15.7%).
    RustyLab ms per call: 0.92 ms.
    
    Polars function µs per call: 504.02 µs (spread 13.7%).
    Polars function ms per call: 0.50 ms.
    
    RustyLab is 0.55x slower (noisy: read with care).
    
    ======== Polars streaming engine ========
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 188.59 µs (spread 10.6%).
    RustyLab ms per call: 0.19 ms.
    
    Polars function µs per call: 135.23 µs (spread 5.4%).
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.72x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1481.45 µs (spread 7.4%).
    RustyLab ms per call: 1.48 ms.
    
    Polars function µs per call: 550.83 µs (spread 12.6%).
    Polars function ms per call: 0.55 ms.
    
    RustyLab is 0.37x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1352.24 µs (spread 5.1%).
    RustyLab ms per call: 1.35 ms.
    
    Polars function µs per call: 416.15 µs (spread 7.0%).
    Polars function ms per call: 0.42 ms.
    
    RustyLab is 0.31x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2699.62 µs (spread 4.2%).
    RustyLab ms per call: 2.70 ms.
    
    Polars function µs per call: 603.92 µs (spread 18.8%).
    Polars function ms per call: 0.60 ms.
    
    RustyLab is 0.22x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2885.63 µs (spread 2.8%).
    RustyLab ms per call: 2.89 ms.
    
    Polars function µs per call: 753.50 µs (spread 4.4%).
    Polars function ms per call: 0.75 ms.
    
    RustyLab is 0.26x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 5738.78 µs (spread 7.0%).
    RustyLab ms per call: 5.74 ms.
    
    Polars function µs per call: 13282.61 µs (spread 8.4%).
    Polars function ms per call: 13.28 ms.
    
    RustyLab is 2.31x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 5191.10 µs (spread 6.2%).
    RustyLab ms per call: 5.19 ms.
    
    Polars function µs per call: 12425.61 µs (spread 2.8%).
    Polars function ms per call: 12.43 ms.
    
    RustyLab is 2.39x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 903.42 µs (spread 14.1%).
    RustyLab ms per call: 0.90 ms.
    
    Polars function µs per call: 491.09 µs (spread 15.6%).
    Polars function ms per call: 0.49 ms.
    
    RustyLab is 0.54x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 886.88 µs (spread 8.6%).
    RustyLab ms per call: 0.89 ms.
    
    Polars function µs per call: 519.38 µs (spread 8.6%).
    Polars function ms per call: 0.52 ms.
    
    RustyLab is 0.59x slower.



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
    
    RustyLab µs per call: 3090.51 µs (spread 12.3%).
    RustyLab ms per call: 3.09 ms.
    
    Polars function µs per call: 2535.69 µs (spread 4.7%).
    Polars function ms per call: 2.54 ms.
    
    RustyLab is 0.82x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 10767.33 µs (spread 4.2%).
    RustyLab ms per call: 10.77 ms.
    
    Polars function µs per call: 6004.96 µs (spread 3.8%).
    Polars function ms per call: 6.00 ms.
    
    RustyLab is 0.56x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 11122.04 µs (spread 3.8%).
    RustyLab ms per call: 11.12 ms.
    
    Polars function µs per call: 5684.56 µs (spread 12.6%).
    Polars function ms per call: 5.68 ms.
    
    RustyLab is 0.51x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 15102.79 µs (spread 2.9%).
    RustyLab ms per call: 15.10 ms.
    
    Polars function µs per call: 5985.29 µs (spread 6.2%).
    Polars function ms per call: 5.99 ms.
    
    RustyLab is 0.40x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 14998.39 µs (spread 0.9%).
    RustyLab ms per call: 15.00 ms.
    
    Polars function µs per call: 5577.77 µs (spread 4.6%).
    Polars function ms per call: 5.58 ms.
    
    RustyLab is 0.37x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 9016.37 µs (spread 8.8%).
    RustyLab ms per call: 9.02 ms.
    
    Polars function µs per call: 9285.07 µs (spread 1.9%).
    Polars function ms per call: 9.29 ms.
    
    RustyLab is 1.03x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 9217.38 µs (spread 2.6%).
    RustyLab ms per call: 9.22 ms.
    
    Polars function µs per call: 6860.53 µs (spread 1.1%).
    Polars function ms per call: 6.86 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 7271.82 µs (spread 1.7%).
    RustyLab ms per call: 7.27 ms.
    
    Polars function µs per call: 5480.94 µs (spread 2.1%).
    Polars function ms per call: 5.48 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 7243.73 µs (spread 2.6%).
    RustyLab ms per call: 7.24 ms.
    
    Polars function µs per call: 5525.88 µs (spread 1.8%).
    Polars function ms per call: 5.53 ms.
    
    RustyLab is 0.76x slower.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 15645.05 µs (spread 1.7%).
    RustyLab ms per call: 15.65 ms.
    
    Polars function µs per call: 9587.11 µs (spread 1.2%).
    Polars function ms per call: 9.59 ms.
    
    RustyLab is 0.61x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 29309.49 µs (spread 1.2%).
    RustyLab ms per call: 29.31 ms.
    
    Polars function µs per call: 13450.18 µs (spread 3.2%).
    Polars function ms per call: 13.45 ms.
    
    RustyLab is 0.46x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 29329.82 µs (spread 1.0%).
    RustyLab ms per call: 29.33 ms.
    
    Polars function µs per call: 13306.17 µs (spread 0.8%).
    Polars function ms per call: 13.31 ms.
    
    RustyLab is 0.45x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 38176.23 µs (spread 1.8%).
    RustyLab ms per call: 38.18 ms.
    
    Polars function µs per call: 14232.34 µs (spread 2.9%).
    Polars function ms per call: 14.23 ms.
    
    RustyLab is 0.37x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 38715.61 µs (spread 1.1%).
    RustyLab ms per call: 38.72 ms.
    
    Polars function µs per call: 14427.13 µs (spread 3.0%).
    Polars function ms per call: 14.43 ms.
    
    RustyLab is 0.37x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 80454.76 µs (spread 2.5%).
    RustyLab ms per call: 80.45 ms.
    
    Polars function µs per call: 17817169.11 µs (spread 0.0%).
    Polars function ms per call: 17817.17 ms.
    
    RustyLab is 221.46x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 89579.90 µs (spread 3.5%).
    RustyLab ms per call: 89.58 ms.
    
    Polars function µs per call: 210909.79 µs (spread 1.1%).
    Polars function ms per call: 210.91 ms.
    
    RustyLab is 2.35x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 24239.13 µs (spread 0.6%).
    RustyLab ms per call: 24.24 ms.
    
    Polars function µs per call: 14346.80 µs (spread 1.3%).
    Polars function ms per call: 14.35 ms.
    
    RustyLab is 0.59x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 24100.90 µs (spread 1.7%).
    RustyLab ms per call: 24.10 ms.
    
    Polars function µs per call: 14125.08 µs (spread 1.9%).
    Polars function ms per call: 14.13 ms.
    
    RustyLab is 0.59x slower.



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
    
    RustyLab µs per call: 83.46 µs (spread 18.6%).
    RustyLab ms per call: 0.08 ms.
    
    Polars function µs per call: 48.91 µs (spread 22.1%).
    Polars function ms per call: 0.05 ms.
    
    RustyLab is 0.59x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1133.01 µs (spread 12.4%).
    RustyLab ms per call: 1.13 ms.
    
    Polars function µs per call: 349.13 µs (spread 4.8%).
    Polars function ms per call: 0.35 ms.
    
    RustyLab is 0.31x slower (noisy: read with care).
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1108.00 µs (spread 4.2%).
    RustyLab ms per call: 1.11 ms.
    
    Polars function µs per call: 355.75 µs (spread 8.1%).
    Polars function ms per call: 0.36 ms.
    
    RustyLab is 0.32x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2295.81 µs (spread 2.6%).
    RustyLab ms per call: 2.30 ms.
    
    Polars function µs per call: 663.47 µs (spread 18.0%).
    Polars function ms per call: 0.66 ms.
    
    RustyLab is 0.29x slower (noisy: read with care).
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2193.95 µs (spread 8.1%).
    RustyLab ms per call: 2.19 ms.
    
    Polars function µs per call: 673.65 µs (spread 17.9%).
    Polars function ms per call: 0.67 ms.
    
    RustyLab is 0.31x slower (noisy: read with care).
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3480.91 µs (spread 12.3%).
    RustyLab ms per call: 3.48 ms.
    
    Polars function µs per call: 2958.45 µs (spread 11.5%).
    Polars function ms per call: 2.96 ms.
    
    RustyLab is 0.85x slower (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3292.31 µs (spread 11.8%).
    RustyLab ms per call: 3.29 ms.
    
    Polars function µs per call: 3207.44 µs (spread 4.7%).
    Polars function ms per call: 3.21 ms.
    
    RustyLab is 0.97x slower (noisy: read with care).
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 421.81 µs (spread 3.9%).
    RustyLab ms per call: 0.42 ms.
    
    Polars function µs per call: 276.87 µs (spread 8.2%).
    Polars function ms per call: 0.28 ms.
    
    RustyLab is 0.66x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 421.00 µs (spread 8.9%).
    RustyLab ms per call: 0.42 ms.
    
    Polars function µs per call: 278.82 µs (spread 9.4%).
    Polars function ms per call: 0.28 ms.
    
    RustyLab is 0.66x slower.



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
    
    RustyLab µs per call: 7460.33 µs (spread 12.5%).
    RustyLab ms per call: 7.46 ms.
    
    Polars function µs per call: 2100.80 µs (spread 18.1%).
    Polars function ms per call: 2.10 ms.
    
    RustyLab is 0.28x slower (noisy: read with care).
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 8789.83 µs (spread 8.2%).
    RustyLab ms per call: 8.79 ms.
    
    Polars function µs per call: 2629.59 µs (spread 4.6%).
    Polars function ms per call: 2.63 ms.
    
    RustyLab is 0.30x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 9025.84 µs (spread 8.1%).
    RustyLab ms per call: 9.03 ms.
    
    Polars function µs per call: 2602.98 µs (spread 18.8%).
    Polars function ms per call: 2.60 ms.
    
    RustyLab is 0.29x slower (noisy: read with care).
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 7827.89 µs (spread 5.9%).
    RustyLab ms per call: 7.83 ms.
    
    Polars function µs per call: 2283.57 µs (spread 3.9%).
    Polars function ms per call: 2.28 ms.
    
    RustyLab is 0.29x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 7842.75 µs (spread 6.2%).
    RustyLab ms per call: 7.84 ms.
    
    Polars function µs per call: 2451.71 µs (spread 8.1%).
    Polars function ms per call: 2.45 ms.
    
    RustyLab is 0.31x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 8122.25 µs (spread 4.3%).
    RustyLab ms per call: 8.12 ms.
    
    Polars function µs per call: 2846.81 µs (spread 9.1%).
    Polars function ms per call: 2.85 ms.
    
    RustyLab is 0.35x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 8239.14 µs (spread 6.8%).
    RustyLab ms per call: 8.24 ms.
    
    Polars function µs per call: 2960.47 µs (spread 11.7%).
    Polars function ms per call: 2.96 ms.
    
    RustyLab is 0.36x slower (noisy: read with care).
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 8606.82 µs (spread 11.6%).
    RustyLab ms per call: 8.61 ms.
    
    Polars function µs per call: 3275.11 µs (spread 6.7%).
    Polars function ms per call: 3.28 ms.
    
    RustyLab is 0.38x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 7879.04 µs (spread 12.4%).
    RustyLab ms per call: 7.88 ms.
    
    Polars function µs per call: 2897.76 µs (spread 23.2%).
    Polars function ms per call: 2.90 ms.
    
    RustyLab is 0.37x slower (noisy: read with care).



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
    │ 10       ┆ 100000 ┆ 0.78  ┆ 0.78  ┆ 0.79  ┆ 0.82  ┆ 0.81  ┆ 0.80     ┆ 0.78   ┆ 0.77  ┆ 0.78  │
    │ 100      ┆ 10000  ┆ 1.44  ┆ 1.24  ┆ 1.49  ┆ 1.32  ┆ 1.70  ┆ 1.62     ┆ 1.50   ┆ 1.44  ┆ 1.40  │
    │ 1000     ┆ 1000   ┆ 5.76  ┆ 6.25  ┆ 6.63  ┆ 7.00  ┆ 7.64  ┆ 7.20     ┆ 5.63   ┆ 6.70  ┆ 6.03  │
    │ 10000    ┆ 100    ┆ 45.23 ┆ 58.85 ┆ 53.52 ┆ 66.96 ┆ 48.25 ┆ 45.75    ┆ 49.61  ┆ 45.28 ┆ 50.08 │
    └──────────┴────────┴───────┴───────┴───────┴───────┴───────┴──────────┴────────┴───────┴───────┘
    Polars time over RustyLab's (above 1: RustyLab is quicker):
    shape: (4, 11)
    ┌────────────────┬────────┬──────┬──────┬──────┬──────┬──────┬──────────┬────────┬──────┬──────┐
    │ rows per group ┆ groups ┆ len  ┆ sum  ┆ mean ┆ var  ┆ std  ┆ quantile ┆ median ┆ min  ┆ max  │
    │ ---            ┆ ---    ┆ ---  ┆ ---  ┆ ---  ┆ ---  ┆ ---  ┆ ---      ┆ ---    ┆ ---  ┆ ---  │
    │ i64            ┆ i64    ┆ f64  ┆ f64  ┆ f64  ┆ f64  ┆ f64  ┆ f64      ┆ f64    ┆ f64  ┆ f64  │
    ╞════════════════╪════════╪══════╪══════╪══════╪══════╪══════╪══════════╪════════╪══════╪══════╡
    │ 10             ┆ 100000 ┆ 0.05 ┆ 0.07 ┆ 0.07 ┆ 0.07 ┆ 0.07 ┆ 0.10     ┆ 0.09   ┆ 0.07 ┆ 0.07 │
    │ 100            ┆ 10000  ┆ 0.16 ┆ 0.24 ┆ 0.20 ┆ 0.24 ┆ 0.20 ┆ 0.26     ┆ 0.23   ┆ 0.21 ┆ 0.21 │
    │ 1000           ┆ 1000   ┆ 0.33 ┆ 0.37 ┆ 0.37 ┆ 0.35 ┆ 0.32 ┆ 0.32     ┆ 0.39   ┆ 0.33 ┆ 0.37 │
    │ 10000          ┆ 100    ┆ 0.28 ┆ 0.32 ┆ 0.29 ┆ 0.32 ┆ 0.49 ┆ 0.54     ┆ 0.49   ┆ 0.37 ┆ 0.34 │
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
    
    RustyLab µs per call: 2616.06 µs (spread 4.0%).
    RustyLab ms per call: 2.62 ms.
    
    Polars function µs per call: 4822.74 µs (spread 5.2%).
    Polars function ms per call: 4.82 ms.
    
    RustyLab is 1.84x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2451.40 µs (spread 4.0%).
    RustyLab ms per call: 2.45 ms.
    
    Polars function µs per call: 4678.34 µs (spread 5.3%).
    Polars function ms per call: 4.68 ms.
    
    RustyLab is 1.91x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 97.18 µs (spread 4.6%).
    RustyLab ms per call: 0.10 ms.
    
    Polars function µs per call: 175.43 µs (spread 2.6%).
    Polars function ms per call: 0.18 ms.
    
    RustyLab is 1.81x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 110.48 µs (spread 6.9%).
    RustyLab ms per call: 0.11 ms.
    
    Polars function µs per call: 180.02 µs (spread 7.2%).
    Polars function ms per call: 0.18 ms.
    
    RustyLab is 1.63x quicker.
    
    ======== 100 chunks ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2281.51 µs (spread 3.1%).
    RustyLab ms per call: 2.28 ms.
    
    Polars function µs per call: 4034.55 µs (spread 6.0%).
    Polars function ms per call: 4.03 ms.
    
    RustyLab is 1.77x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2240.83 µs (spread 4.5%).
    RustyLab ms per call: 2.24 ms.
    
    Polars function µs per call: 4023.54 µs (spread 3.4%).
    Polars function ms per call: 4.02 ms.
    
    RustyLab is 1.80x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 110.56 µs (spread 7.3%).
    RustyLab ms per call: 0.11 ms.
    
    Polars function µs per call: 85.98 µs (spread 5.2%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 0.78x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 117.45 µs (spread 1.7%).
    RustyLab ms per call: 0.12 ms.
    
    Polars function µs per call: 87.66 µs (spread 4.9%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 0.75x slower.
    
    ======== Float32 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2247.29 µs (spread 2.5%).
    RustyLab ms per call: 2.25 ms.
    
    Polars function µs per call: 1336.17 µs (spread 3.6%).
    Polars function ms per call: 1.34 ms.
    
    RustyLab is 0.59x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2084.14 µs (spread 1.1%).
    RustyLab ms per call: 2.08 ms.
    
    Polars function µs per call: 1878.12 µs (spread 0.6%).
    Polars function ms per call: 1.88 ms.
    
    RustyLab is 0.90x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 63.75 µs (spread 10.2%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 40.66 µs (spread 0.6%).
    Polars function ms per call: 0.04 ms.
    
    RustyLab is 0.64x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 58.90 µs (spread 14.2%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 41.20 µs (spread 2.8%).
    Polars function ms per call: 0.04 ms.
    
    RustyLab is 0.70x slower (noisy: read with care).
    
    ======== Int32 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2005.25 µs (spread 4.3%).
    RustyLab ms per call: 2.01 ms.
    
    Polars function µs per call: 1176.76 µs (spread 6.2%).
    Polars function ms per call: 1.18 ms.
    
    RustyLab is 0.59x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1672.90 µs (spread 7.3%).
    RustyLab ms per call: 1.67 ms.
    
    Polars function µs per call: 1026.66 µs (spread 2.2%).
    Polars function ms per call: 1.03 ms.
    
    RustyLab is 0.61x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 34.15 µs (spread 7.6%).
    RustyLab ms per call: 0.03 ms.
    
    Polars function µs per call: 32.15 µs (spread 12.5%).
    Polars function ms per call: 0.03 ms.
    
    RustyLab is 0.94x slower (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 30.77 µs (spread 7.9%).
    RustyLab ms per call: 0.03 ms.
    
    Polars function µs per call: 31.98 µs (spread 2.8%).
    Polars function ms per call: 0.03 ms.
    
    RustyLab is 1.04x quicker.
    
    ======== Int64 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 1988.99 µs (spread 1.5%).
    RustyLab ms per call: 1.99 ms.
    
    Polars function µs per call: 1354.74 µs (spread 0.7%).
    Polars function ms per call: 1.35 ms.
    
    RustyLab is 0.68x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1674.18 µs (spread 3.5%).
    RustyLab ms per call: 1.67 ms.
    
    Polars function µs per call: 1265.62 µs (spread 1.5%).
    Polars function ms per call: 1.27 ms.
    
    RustyLab is 0.76x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 40.98 µs (spread 18.5%).
    RustyLab ms per call: 0.04 ms.
    
    Polars function µs per call: 81.15 µs (spread 2.3%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.98x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 32.48 µs (spread 5.7%).
    RustyLab ms per call: 0.03 ms.
    
    Polars function µs per call: 82.90 µs (spread 1.4%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 2.55x quicker.
    
    ======== Int128 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3230.59 µs (spread 4.4%).
    RustyLab ms per call: 3.23 ms.
    
    Polars function µs per call: 2861.84 µs (spread 6.4%).
    Polars function ms per call: 2.86 ms.
    
    RustyLab is 0.89x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2754.92 µs (spread 1.4%).
    RustyLab ms per call: 2.75 ms.
    
    Polars function µs per call: 2667.72 µs (spread 5.9%).
    Polars function ms per call: 2.67 ms.
    
    RustyLab is 0.97x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 141.89 µs (spread 6.8%).
    RustyLab ms per call: 0.14 ms.
    
    Polars function µs per call: 337.04 µs (spread 7.2%).
    Polars function ms per call: 0.34 ms.
    
    RustyLab is 2.38x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 133.49 µs (spread 7.6%).
    RustyLab ms per call: 0.13 ms.
    
    Polars function µs per call: 376.20 µs (spread 4.3%).
    Polars function ms per call: 0.38 ms.
    
    RustyLab is 2.82x quicker.
    
    ======== List of integers past 2**53 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 17624.16 µs (spread 4.7%).
    RustyLab ms per call: 17.62 ms.
    
    Polars function µs per call: 10800.09 µs (spread 3.5%).
    Polars function ms per call: 10.80 ms.
    
    RustyLab is 0.61x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 17953.51 µs (spread 9.3%).
    RustyLab ms per call: 17.95 ms.
    
    Polars function µs per call: 11440.41 µs (spread 11.0%).
    Polars function ms per call: 11.44 ms.
    
    RustyLab is 0.64x slower (noisy: read with care).
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 15830.82 µs (spread 6.2%).
    RustyLab ms per call: 15.83 ms.
    
    Polars function µs per call: 9658.36 µs (spread 0.8%).
    Polars function ms per call: 9.66 ms.
    
    RustyLab is 0.61x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 16364.94 µs (spread 16.6%).
    RustyLab ms per call: 16.36 ms.
    
    Polars function µs per call: 9418.50 µs (spread 5.3%).
    Polars function ms per call: 9.42 ms.
    
    RustyLab is 0.58x slower (noisy: read with care).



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
    
    RustyLab µs per call: 2295.48 µs (spread 5.0%).
    RustyLab ms per call: 2.30 ms.
    
    Polars function µs per call: 1342.79 µs (spread 9.6%).
    Polars function ms per call: 1.34 ms.
    
    RustyLab is 0.58x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2330.80 µs (spread 1.2%).
    RustyLab ms per call: 2.33 ms.
    
    Polars function µs per call: 1946.58 µs (spread 1.8%).
    Polars function ms per call: 1.95 ms.
    
    RustyLab is 0.84x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 50.22 µs (spread 6.5%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 89.34 µs (spread 6.1%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 1.78x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 57.18 µs (spread 6.6%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 81.37 µs (spread 1.7%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.42x quicker.
    
    ======== sorted ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2076.13 µs (spread 10.9%).
    RustyLab ms per call: 2.08 ms.
    
    Polars function µs per call: 1219.26 µs (spread 1.7%).
    Polars function ms per call: 1.22 ms.
    
    RustyLab is 0.59x slower (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1956.69 µs (spread 1.1%).
    RustyLab ms per call: 1.96 ms.
    
    Polars function µs per call: 1839.98 µs (spread 1.2%).
    Polars function ms per call: 1.84 ms.
    
    RustyLab is 0.94x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 50.48 µs (spread 9.6%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 84.69 µs (spread 5.8%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.68x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 52.06 µs (spread 9.7%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 89.76 µs (spread 9.9%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 1.72x quicker.
    
    ======== sorted (flag set) ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 1.99 µs (spread 1.5%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.26 µs (spread 35.1%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.13x slower (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1.92 µs (spread 1.1%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.17 µs (spread 0.6%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.09x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 1.77 µs (spread 1.0%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.13 µs (spread 2.2%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.07x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 1.76 µs (spread 1.6%).
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.13 µs (spread 2.0%).
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.08x slower.
    
    ======== reversed ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2801.35 µs (spread 3.6%).
    RustyLab ms per call: 2.80 ms.
    
    Polars function µs per call: 1939.73 µs (spread 9.8%).
    Polars function ms per call: 1.94 ms.
    
    RustyLab is 0.69x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2194.11 µs (spread 6.2%).
    RustyLab ms per call: 2.19 ms.
    
    Polars function µs per call: 2120.81 µs (spread 3.8%).
    Polars function ms per call: 2.12 ms.
    
    RustyLab is 0.97x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 56.39 µs (spread 13.2%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 82.64 µs (spread 6.6%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.47x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 53.17 µs (spread 12.2%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 83.01 µs (spread 2.4%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.56x quicker (noisy: read with care).
    
    ======== organ pipe ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2846.62 µs (spread 3.8%).
    RustyLab ms per call: 2.85 ms.
    
    Polars function µs per call: 1794.92 µs (spread 4.6%).
    Polars function ms per call: 1.79 ms.
    
    RustyLab is 0.63x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3400.16 µs (spread 5.2%).
    RustyLab ms per call: 3.40 ms.
    
    Polars function µs per call: 2956.77 µs (spread 0.5%).
    Polars function ms per call: 2.96 ms.
    
    RustyLab is 0.87x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 48.94 µs (spread 9.9%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 83.95 µs (spread 5.0%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.72x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 57.88 µs (spread 33.2%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 91.33 µs (spread 6.0%).
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 1.58x quicker (noisy: read with care).
    
    ======== few distinct ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2371.51 µs (spread 13.1%).
    RustyLab ms per call: 2.37 ms.
    
    Polars function µs per call: 1441.27 µs (spread 2.4%).
    Polars function ms per call: 1.44 ms.
    
    RustyLab is 0.61x slower (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2338.94 µs (spread 6.2%).
    RustyLab ms per call: 2.34 ms.
    
    Polars function µs per call: 2264.97 µs (spread 4.4%).
    Polars function ms per call: 2.26 ms.
    
    RustyLab is 0.97x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 52.03 µs (spread 16.4%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 80.95 µs (spread 10.4%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.56x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 50.02 µs (spread 10.5%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 82.12 µs (spread 4.0%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.64x quicker (noisy: read with care).
    
    ======== constant ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2657.05 µs (spread 15.1%).
    RustyLab ms per call: 2.66 ms.
    
    Polars function µs per call: 1920.72 µs (spread 6.6%).
    Polars function ms per call: 1.92 ms.
    
    RustyLab is 0.72x slower (noisy: read with care).
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2324.89 µs (spread 3.4%).
    RustyLab ms per call: 2.32 ms.
    
    Polars function µs per call: 2410.24 µs (spread 3.1%).
    Polars function ms per call: 2.41 ms.
    
    RustyLab is 1.04x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 47.73 µs (spread 10.3%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 82.89 µs (spread 7.3%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.74x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 50.43 µs (spread 8.9%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 84.34 µs (spread 8.0%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.67x quicker.
    
    ======== heavy tailed ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2621.83 µs (spread 7.8%).
    RustyLab ms per call: 2.62 ms.
    
    Polars function µs per call: 1511.47 µs (spread 2.6%).
    Polars function ms per call: 1.51 ms.
    
    RustyLab is 0.58x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2384.47 µs (spread 5.1%).
    RustyLab ms per call: 2.38 ms.
    
    Polars function µs per call: 2267.83 µs (spread 3.9%).
    Polars function ms per call: 2.27 ms.
    
    RustyLab is 0.95x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 52.30 µs (spread 12.2%).
    RustyLab ms per call: 0.05 ms.
    
    Polars function µs per call: 80.85 µs (spread 5.6%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.55x quicker (noisy: read with care).
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 58.74 µs (spread 14.5%).
    RustyLab ms per call: 0.06 ms.
    
    Polars function µs per call: 82.85 µs (spread 0.9%).
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 1.41x quicker (noisy: read with care).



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
    │ 1      ┆ 2.31               ┆ 3.69             ┆ 4.39           ┆ 9.24     ┆ 0.32       │
    │ 10     ┆ 4.55               ┆ 4.64             ┆ 4.27           ┆ 19.74    ┆ 0.23       │
    │ 100    ┆ 4.27               ┆ 5.66             ┆ 4.15           ┆ 30.97    ┆ 0.28       │
    │ 1000   ┆ 5.19               ┆ 6.35             ┆ 4.53           ┆ 42.85    ┆ 0.17       │
    │ 10000  ┆ 7.11               ┆ 8.37             ┆ 8.16           ┆ 57.84    ┆ 0.22       │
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
    │ normal f64            ┆ 1      ┆ 2      ┆ 0.185   │
    │ normal f64            ┆ 99     ┆ 3      ┆ 1.024   │
    │ normal f64            ┆ 1000   ┆ 3      ┆ 1.285   │
    │ prices in [100; 200)  ┆ 1      ┆ 2      ┆ 0.187   │
    │ prices in [100; 200)  ┆ 99     ┆ 3      ┆ 0.541   │
    │ prices in [100; 200)  ┆ 1000   ┆ 3      ┆ 0.643   │
    │ ns timestamps, 1 year ┆ 1      ┆ 2      ┆ 0.156   │
    │ ns timestamps, 1 year ┆ 99     ┆ 3      ┆ 1.108   │
    │ ns timestamps, 1 year ┆ 1000   ┆ 3      ┆ 1.284   │
    │ row numbers           ┆ 1      ┆ 3      ┆ 0.125   │
    │ row numbers           ┆ 99     ┆ 3      ┆ 0.262   │
    │ row numbers           ┆ 1000   ┆ 3      ┆ 0.431   │
    │ small integers        ┆ 1      ┆ 2      ┆ 0.107   │
    │ small integers        ┆ 99     ┆ 2      ┆ 0.095   │
    │ small integers        ┆ 1000   ┆ 2      ┆ 0.095   │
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
    │ rustylab median, LazyFrame ┆ 48.8          │
    │ rustylab median, Series    ┆ 166.1         │
    │ polars median, streaming   ┆ 172.8         │
    │ polars median, in-memory   ┆ 163.5         │
    │ numpy median               ┆ 322.2         │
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
    │ overhead                  ┆ 0.00                ┆ 0.00              ┆ 6.08         ┆ 0           │
    │ list                      ┆ 176.88              ┆ 131.67            ┆ 0.75         ┆ 1           │
    │ series                    ┆ 7.21                ┆ 4.74              ┆ 0.56         ┆ 6           │
    │ dataframe                 ┆ 15.03               ┆ 11.12             ┆ 0.87         ┆ 6           │
    │ lazyframe                 ┆ 21.09               ┆ 11.54             ┆ 0.34         ┆ 6           │
    │ lazyframe (streaming)     ┆ 21.33               ┆ 29.18             ┆ 0.54         ┆ 4           │
    │ wide dataframe            ┆ 87.83               ┆ 52.94             ┆ 0.74         ┆ 2           │
    │ wide lazyframe            ┆ 369.55              ┆ 18121.55          ┆ 0.59         ┆ 0           │
    │ (streaming)               ┆                     ┆                   ┆              ┆             │
    │ expression (select)       ┆ 14.43               ┆ 8.81              ┆ 0.59         ┆ 6           │
    │ expression (group_by)     ┆ 73.79               ┆ 24.05             ┆ 0.31         ┆ 5           │
    │ kind: 10% nulls           ┆ 5.28                ┆ 9.86              ┆ 1.82         ┆ 0           │
    │ kind: 100 chunks          ┆ 4.75                ┆ 8.23              ┆ 1.27         ┆ 0           │
    │ kind: Float32             ┆ 4.45                ┆ 3.30              ┆ 0.67         ┆ 2           │
    │ kind: Int32               ┆ 3.74                ┆ 2.27              ┆ 0.78         ┆ 1           │
    │ kind: Int64               ┆ 3.74                ┆ 2.78              ┆ 1.37         ┆ 1           │
    │ kind: Int128              ┆ 6.26                ┆ 6.24              ┆ 1.67         ┆ 0           │
    │ kind: list past 2**53     ┆ 67.77               ┆ 41.32             ┆ 0.61         ┆ 2           │
    │ shape: random             ┆ 4.73                ┆ 3.46              ┆ 1.13         ┆ 0           │
    │ shape: sorted             ┆ 4.14                ┆ 3.23              ┆ 1.31         ┆ 1           │
    │ shape: sorted (flag set)  ┆ 0.01                ┆ 0.00              ┆ 0.08         ┆ 1           │
    │ shape: reversed           ┆ 5.11                ┆ 4.23              ┆ 1.22         ┆ 2           │
    │ shape: organ pipe         ┆ 6.35                ┆ 4.93              ┆ 1.22         ┆ 1           │
    │ shape: few distinct       ┆ 4.81                ┆ 3.87              ┆ 1.26         ┆ 3           │
    │ shape: constant           ┆ 5.08                ┆ 4.50              ┆ 1.35         ┆ 2           │
    │ shape: heavy tailed       ┆ 5.12                ┆ 3.94              ┆ 1.18         ┆ 2           │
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
    │ mean     ┆ 10    ┆ 74.25               ┆ 37.18             ┆ 0.38         ┆ 5           │
    │ len      ┆ 9     ┆ 47.19               ┆ 30.11             ┆ 0.61         ┆ 8           │
    │ sum      ┆ 9     ┆ 74.13               ┆ 38.06             ┆ 0.37         ┆ 4           │
    │ var      ┆ 9     ┆ 91.62               ┆ 40.00             ┆ 0.29         ┆ 5           │
    │ std      ┆ 9     ┆ 91.78               ┆ 39.54             ┆ 0.32         ┆ 3           │
    │ quantile ┆ 24    ┆ 188.75              ┆ 17907.87          ┆ 0.69         ┆ 5           │
    │ median   ┆ 24    ┆ 194.95              ┆ 306.15            ┆ 0.95         ┆ 3           │
    │ min      ┆ 24    ┆ 78.16               ┆ 49.87             ┆ 0.95         ┆ 11          │
    │ max      ┆ 24    ┆ 77.66               ┆ 48.99             ┆ 0.95         ┆ 10          │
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

    On average, RustyLab is 0.71x slower than alternative module(s).
    RustyLab was slower in 106 out of 142 individual tests (74.6%).
    54 of 142 tests had a spread above 10% on one side or both; their ratios are the least reliable.

