```python
#-----------------------------------------------------------------------------#
# ---- NATIVE MODULES
#-----------------------------------------------------------------------------#
import platform
import sys
import getpass
import math
import random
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
print(f"Benchmark execution: {datetime_now_formatted} (Timezone: {timezone_name})")
```

    Username: esuriddick
    Operating System: Linux
    Python version: 3.12
    Polars version: 1.43.2
    Benchmark execution: 31 October 2026 (12:41:39) (Timezone: GMT)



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

def compare(group, function, rustylab_fn, polars_fn, runs):
    # Doubles as a correctness check, and warms both functions before the first run.
    agree(rustylab_fn(), polars_fn())

    rustylab_time_per_call = timeit(rustylab_fn, number = runs) / runs
    alt_func_time_per_call = timeit(polars_fn, number = runs) / runs

    print(f"\n---- Function '{function}' ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nPolars function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"Polars function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    benchmark_rows.append({
        "input": group,
        "function": function,
        "rustylab_ms": rustylab_time_per_call * 1_000,
        "polars_ms": alt_func_time_per_call * 1_000,
        "ratio": ratio,
    })
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```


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
    
    RustyLab µs per call: 12.85 µs.
    RustyLab ms per call: 0.01 ms.
    
    Polars function µs per call: 3.01 µs.
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.23x slower.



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
    
    RustyLab µs per call: 17755.91 µs.
    RustyLab ms per call: 17.76 ms.
    
    Polars function µs per call: 13412.98 µs.
    Polars function ms per call: 13.41 ms.
    
    RustyLab is 0.76x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 18718.36 µs.
    RustyLab ms per call: 18.72 ms.
    
    Polars function µs per call: 13719.88 µs.
    Polars function ms per call: 13.72 ms.
    
    RustyLab is 0.73x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 19167.00 µs.
    RustyLab ms per call: 19.17 ms.
    
    Polars function µs per call: 13201.22 µs.
    Polars function ms per call: 13.20 ms.
    
    RustyLab is 0.69x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 19277.00 µs.
    RustyLab ms per call: 19.28 ms.
    
    Polars function µs per call: 13839.60 µs.
    Polars function ms per call: 13.84 ms.
    
    RustyLab is 0.72x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 19103.22 µs.
    RustyLab ms per call: 19.10 ms.
    
    Polars function µs per call: 13716.94 µs.
    Polars function ms per call: 13.72 ms.
    
    RustyLab is 0.72x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 22048.76 µs.
    RustyLab ms per call: 22.05 ms.
    
    Polars function µs per call: 15017.71 µs.
    Polars function ms per call: 15.02 ms.
    
    RustyLab is 0.68x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 20826.93 µs.
    RustyLab ms per call: 20.83 ms.
    
    Polars function µs per call: 15705.20 µs.
    Polars function ms per call: 15.71 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 18196.51 µs.
    RustyLab ms per call: 18.20 ms.
    
    Polars function µs per call: 13439.75 µs.
    Polars function ms per call: 13.44 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 18300.34 µs.
    RustyLab ms per call: 18.30 ms.
    
    Polars function µs per call: 13368.00 µs.
    Polars function ms per call: 13.37 ms.
    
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
    
    RustyLab µs per call: 1.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    Polars function µs per call: 0.09 µs.
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.07x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 505.60 µs.
    RustyLab ms per call: 0.51 ms.
    
    Polars function µs per call: 93.29 µs.
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 0.18x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 465.62 µs.
    RustyLab ms per call: 0.47 ms.
    
    Polars function µs per call: 82.37 µs.
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 0.18x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 875.86 µs.
    RustyLab ms per call: 0.88 ms.
    
    Polars function µs per call: 643.72 µs.
    Polars function ms per call: 0.64 ms.
    
    RustyLab is 0.73x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 660.06 µs.
    RustyLab ms per call: 0.66 ms.
    
    Polars function µs per call: 562.73 µs.
    Polars function ms per call: 0.56 ms.
    
    RustyLab is 0.85x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3081.32 µs.
    RustyLab ms per call: 3.08 ms.
    
    Polars function µs per call: 1389.86 µs.
    Polars function ms per call: 1.39 ms.
    
    RustyLab is 0.45x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2800.20 µs.
    RustyLab ms per call: 2.80 ms.
    
    Polars function µs per call: 2002.70 µs.
    Polars function ms per call: 2.00 ms.
    
    RustyLab is 0.72x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 128.31 µs.
    RustyLab ms per call: 0.13 ms.
    
    Polars function µs per call: 135.51 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 1.06x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 134.46 µs.
    RustyLab ms per call: 0.13 ms.
    
    Polars function µs per call: 151.27 µs.
    Polars function ms per call: 0.15 ms.
    
    RustyLab is 1.13x quicker.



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
    
    RustyLab µs per call: 22.87 µs.
    RustyLab ms per call: 0.02 ms.
    
    Polars function µs per call: 54.56 µs.
    Polars function ms per call: 0.05 ms.
    
    RustyLab is 2.39x quicker.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1077.55 µs.
    RustyLab ms per call: 1.08 ms.
    
    Polars function µs per call: 430.83 µs.
    Polars function ms per call: 0.43 ms.
    
    RustyLab is 0.40x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1005.52 µs.
    RustyLab ms per call: 1.01 ms.
    
    Polars function µs per call: 407.19 µs.
    Polars function ms per call: 0.41 ms.
    
    RustyLab is 0.40x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2182.66 µs.
    RustyLab ms per call: 2.18 ms.
    
    Polars function µs per call: 896.10 µs.
    Polars function ms per call: 0.90 ms.
    
    RustyLab is 0.41x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2041.34 µs.
    RustyLab ms per call: 2.04 ms.
    
    Polars function µs per call: 898.14 µs.
    Polars function ms per call: 0.90 ms.
    
    RustyLab is 0.44x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 4109.42 µs.
    RustyLab ms per call: 4.11 ms.
    
    Polars function µs per call: 3186.32 µs.
    Polars function ms per call: 3.19 ms.
    
    RustyLab is 0.78x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3703.81 µs.
    RustyLab ms per call: 3.70 ms.
    
    Polars function µs per call: 3540.08 µs.
    Polars function ms per call: 3.54 ms.
    
    RustyLab is 0.96x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 436.16 µs.
    RustyLab ms per call: 0.44 ms.
    
    Polars function µs per call: 349.44 µs.
    Polars function ms per call: 0.35 ms.
    
    RustyLab is 0.80x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 439.51 µs.
    RustyLab ms per call: 0.44 ms.
    
    Polars function µs per call: 351.47 µs.
    Polars function ms per call: 0.35 ms.
    
    RustyLab is 0.80x slower.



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
    
    RustyLab µs per call: 637.52 µs.
    RustyLab ms per call: 0.64 ms.
    
    Polars function µs per call: 65.36 µs.
    Polars function ms per call: 0.07 ms.
    
    RustyLab is 0.10x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1499.38 µs.
    RustyLab ms per call: 1.50 ms.
    
    Polars function µs per call: 363.41 µs.
    Polars function ms per call: 0.36 ms.
    
    RustyLab is 0.24x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1385.06 µs.
    RustyLab ms per call: 1.39 ms.
    
    Polars function µs per call: 377.86 µs.
    Polars function ms per call: 0.38 ms.
    
    RustyLab is 0.27x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2667.90 µs.
    RustyLab ms per call: 2.67 ms.
    
    Polars function µs per call: 890.92 µs.
    Polars function ms per call: 0.89 ms.
    
    RustyLab is 0.33x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2562.83 µs.
    RustyLab ms per call: 2.56 ms.
    
    Polars function µs per call: 832.38 µs.
    Polars function ms per call: 0.83 ms.
    
    RustyLab is 0.32x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 12335.29 µs.
    RustyLab ms per call: 12.34 ms.
    
    Polars function µs per call: 3340.73 µs.
    Polars function ms per call: 3.34 ms.
    
    RustyLab is 0.27x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 14669.98 µs.
    RustyLab ms per call: 14.67 ms.
    
    Polars function µs per call: 3482.03 µs.
    Polars function ms per call: 3.48 ms.
    
    RustyLab is 0.24x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 924.48 µs.
    RustyLab ms per call: 0.92 ms.
    
    Polars function µs per call: 351.68 µs.
    Polars function ms per call: 0.35 ms.
    
    RustyLab is 0.38x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 899.96 µs.
    RustyLab ms per call: 0.90 ms.
    
    Polars function µs per call: 374.28 µs.
    Polars function ms per call: 0.37 ms.
    
    RustyLab is 0.42x slower.
    
    ======== Polars streaming engine ========
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 563.43 µs.
    RustyLab ms per call: 0.56 ms.
    
    Polars function µs per call: 141.08 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.25x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1348.06 µs.
    RustyLab ms per call: 1.35 ms.
    
    Polars function µs per call: 495.81 µs.
    Polars function ms per call: 0.50 ms.
    
    RustyLab is 0.37x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1429.11 µs.
    RustyLab ms per call: 1.43 ms.
    
    Polars function µs per call: 434.10 µs.
    Polars function ms per call: 0.43 ms.
    
    RustyLab is 0.30x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2615.57 µs.
    RustyLab ms per call: 2.62 ms.
    
    Polars function µs per call: 571.83 µs.
    Polars function ms per call: 0.57 ms.
    
    RustyLab is 0.22x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2603.08 µs.
    RustyLab ms per call: 2.60 ms.
    
    Polars function µs per call: 639.75 µs.
    Polars function ms per call: 0.64 ms.
    
    RustyLab is 0.25x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 12682.72 µs.
    RustyLab ms per call: 12.68 ms.
    
    Polars function µs per call: 12225.17 µs.
    Polars function ms per call: 12.23 ms.
    
    RustyLab is 0.96x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 15071.72 µs.
    RustyLab ms per call: 15.07 ms.
    
    Polars function µs per call: 11991.18 µs.
    Polars function ms per call: 11.99 ms.
    
    RustyLab is 0.80x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 985.53 µs.
    RustyLab ms per call: 0.99 ms.
    
    Polars function µs per call: 456.89 µs.
    Polars function ms per call: 0.46 ms.
    
    RustyLab is 0.46x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 1012.53 µs.
    RustyLab ms per call: 1.01 ms.
    
    Polars function µs per call: 455.53 µs.
    Polars function ms per call: 0.46 ms.
    
    RustyLab is 0.45x slower.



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
    
    RustyLab µs per call: 2964.89 µs.
    RustyLab ms per call: 2.96 ms.
    
    Polars function µs per call: 2394.28 µs.
    Polars function ms per call: 2.39 ms.
    
    RustyLab is 0.81x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 10123.38 µs.
    RustyLab ms per call: 10.12 ms.
    
    Polars function µs per call: 5229.92 µs.
    Polars function ms per call: 5.23 ms.
    
    RustyLab is 0.52x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 10167.49 µs.
    RustyLab ms per call: 10.17 ms.
    
    Polars function µs per call: 5311.73 µs.
    Polars function ms per call: 5.31 ms.
    
    RustyLab is 0.52x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 14605.49 µs.
    RustyLab ms per call: 14.61 ms.
    
    Polars function µs per call: 5379.27 µs.
    Polars function ms per call: 5.38 ms.
    
    RustyLab is 0.37x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 14799.75 µs.
    RustyLab ms per call: 14.80 ms.
    
    Polars function µs per call: 5437.03 µs.
    Polars function ms per call: 5.44 ms.
    
    RustyLab is 0.37x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 10802.10 µs.
    RustyLab ms per call: 10.80 ms.
    
    Polars function µs per call: 9137.55 µs.
    Polars function ms per call: 9.14 ms.
    
    RustyLab is 0.85x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 10188.05 µs.
    RustyLab ms per call: 10.19 ms.
    
    Polars function µs per call: 6597.74 µs.
    Polars function ms per call: 6.60 ms.
    
    RustyLab is 0.65x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 6954.21 µs.
    RustyLab ms per call: 6.95 ms.
    
    Polars function µs per call: 5088.73 µs.
    Polars function ms per call: 5.09 ms.
    
    RustyLab is 0.73x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 6985.39 µs.
    RustyLab ms per call: 6.99 ms.
    
    Polars function µs per call: 5313.03 µs.
    Polars function ms per call: 5.31 ms.
    
    RustyLab is 0.76x slower.
    
    ---- Function 'len' ----
    
    RustyLab µs per call: 24105.42 µs.
    RustyLab ms per call: 24.11 ms.
    
    Polars function µs per call: 9674.74 µs.
    Polars function ms per call: 9.67 ms.
    
    RustyLab is 0.40x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 28283.95 µs.
    RustyLab ms per call: 28.28 ms.
    
    Polars function µs per call: 12869.02 µs.
    Polars function ms per call: 12.87 ms.
    
    RustyLab is 0.45x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 29210.99 µs.
    RustyLab ms per call: 29.21 ms.
    
    Polars function µs per call: 13269.57 µs.
    Polars function ms per call: 13.27 ms.
    
    RustyLab is 0.45x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 41306.63 µs.
    RustyLab ms per call: 41.31 ms.
    
    Polars function µs per call: 14185.29 µs.
    Polars function ms per call: 14.19 ms.
    
    RustyLab is 0.34x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 41164.99 µs.
    RustyLab ms per call: 41.16 ms.
    
    Polars function µs per call: 14246.40 µs.
    Polars function ms per call: 14.25 ms.
    
    RustyLab is 0.35x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 84987.74 µs.
    RustyLab ms per call: 84.99 ms.
    
    Polars function µs per call: 17811670.18 µs.
    Polars function ms per call: 17811.67 ms.
    
    RustyLab is 209.58x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 87682.33 µs.
    RustyLab ms per call: 87.68 ms.
    
    Polars function µs per call: 203085.85 µs.
    Polars function ms per call: 203.09 ms.
    
    RustyLab is 2.32x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 25837.91 µs.
    RustyLab ms per call: 25.84 ms.
    
    Polars function µs per call: 14726.38 µs.
    Polars function ms per call: 14.73 ms.
    
    RustyLab is 0.57x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 25825.18 µs.
    RustyLab ms per call: 25.83 ms.
    
    Polars function µs per call: 14725.71 µs.
    Polars function ms per call: 14.73 ms.
    
    RustyLab is 0.57x slower.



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
    
    RustyLab µs per call: 107.16 µs.
    RustyLab ms per call: 0.11 ms.
    
    Polars function µs per call: 53.47 µs.
    Polars function ms per call: 0.05 ms.
    
    RustyLab is 0.50x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 1645.35 µs.
    RustyLab ms per call: 1.65 ms.
    
    Polars function µs per call: 484.27 µs.
    Polars function ms per call: 0.48 ms.
    
    RustyLab is 0.29x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 1077.66 µs.
    RustyLab ms per call: 1.08 ms.
    
    Polars function µs per call: 376.93 µs.
    Polars function ms per call: 0.38 ms.
    
    RustyLab is 0.35x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 2310.44 µs.
    RustyLab ms per call: 2.31 ms.
    
    Polars function µs per call: 835.08 µs.
    Polars function ms per call: 0.84 ms.
    
    RustyLab is 0.36x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 2187.24 µs.
    RustyLab ms per call: 2.19 ms.
    
    Polars function µs per call: 835.96 µs.
    Polars function ms per call: 0.84 ms.
    
    RustyLab is 0.38x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 4485.64 µs.
    RustyLab ms per call: 4.49 ms.
    
    Polars function µs per call: 3328.71 µs.
    Polars function ms per call: 3.33 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 4303.15 µs.
    RustyLab ms per call: 4.30 ms.
    
    Polars function µs per call: 3495.22 µs.
    Polars function ms per call: 3.50 ms.
    
    RustyLab is 0.81x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 606.00 µs.
    RustyLab ms per call: 0.61 ms.
    
    Polars function µs per call: 379.91 µs.
    Polars function ms per call: 0.38 ms.
    
    RustyLab is 0.63x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 559.37 µs.
    RustyLab ms per call: 0.56 ms.
    
    Polars function µs per call: 375.66 µs.
    Polars function ms per call: 0.38 ms.
    
    RustyLab is 0.67x slower.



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
    
    RustyLab µs per call: 8338.56 µs.
    RustyLab ms per call: 8.34 ms.
    
    Polars function µs per call: 2267.75 µs.
    Polars function ms per call: 2.27 ms.
    
    RustyLab is 0.27x slower.
    
    ---- Function 'sum' ----
    
    RustyLab µs per call: 10048.95 µs.
    RustyLab ms per call: 10.05 ms.
    
    Polars function µs per call: 2793.72 µs.
    Polars function ms per call: 2.79 ms.
    
    RustyLab is 0.28x slower.
    
    ---- Function 'mean' ----
    
    RustyLab µs per call: 9676.73 µs.
    RustyLab ms per call: 9.68 ms.
    
    Polars function µs per call: 2819.84 µs.
    Polars function ms per call: 2.82 ms.
    
    RustyLab is 0.29x slower.
    
    ---- Function 'var' ----
    
    RustyLab µs per call: 11537.67 µs.
    RustyLab ms per call: 11.54 ms.
    
    Polars function µs per call: 2887.11 µs.
    Polars function ms per call: 2.89 ms.
    
    RustyLab is 0.25x slower.
    
    ---- Function 'std' ----
    
    RustyLab µs per call: 11330.02 µs.
    RustyLab ms per call: 11.33 ms.
    
    Polars function µs per call: 2906.74 µs.
    Polars function ms per call: 2.91 ms.
    
    RustyLab is 0.26x slower.
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 9459.56 µs.
    RustyLab ms per call: 9.46 ms.
    
    Polars function µs per call: 2953.61 µs.
    Polars function ms per call: 2.95 ms.
    
    RustyLab is 0.31x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 9560.33 µs.
    RustyLab ms per call: 9.56 ms.
    
    Polars function µs per call: 3010.49 µs.
    Polars function ms per call: 3.01 ms.
    
    RustyLab is 0.31x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 9334.82 µs.
    RustyLab ms per call: 9.33 ms.
    
    Polars function µs per call: 3331.41 µs.
    Polars function ms per call: 3.33 ms.
    
    RustyLab is 0.36x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 9590.26 µs.
    RustyLab ms per call: 9.59 ms.
    
    Polars function µs per call: 2790.02 µs.
    Polars function ms per call: 2.79 ms.
    
    RustyLab is 0.29x slower.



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
    
    RustyLab µs per call: 3495.01 µs.
    RustyLab ms per call: 3.50 ms.
    
    Polars function µs per call: 4551.32 µs.
    Polars function ms per call: 4.55 ms.
    
    RustyLab is 1.30x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3045.67 µs.
    RustyLab ms per call: 3.05 ms.
    
    Polars function µs per call: 4453.43 µs.
    Polars function ms per call: 4.45 ms.
    
    RustyLab is 1.46x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 213.02 µs.
    RustyLab ms per call: 0.21 ms.
    
    Polars function µs per call: 212.52 µs.
    Polars function ms per call: 0.21 ms.
    
    RustyLab is 1.00x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 238.99 µs.
    RustyLab ms per call: 0.24 ms.
    
    Polars function µs per call: 200.42 µs.
    Polars function ms per call: 0.20 ms.
    
    RustyLab is 0.84x slower.
    
    ======== 100 chunks ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3323.63 µs.
    RustyLab ms per call: 3.32 ms.
    
    Polars function µs per call: 4243.66 µs.
    Polars function ms per call: 4.24 ms.
    
    RustyLab is 1.28x quicker.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2994.90 µs.
    RustyLab ms per call: 2.99 ms.
    
    Polars function µs per call: 4269.34 µs.
    Polars function ms per call: 4.27 ms.
    
    RustyLab is 1.43x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 237.03 µs.
    RustyLab ms per call: 0.24 ms.
    
    Polars function µs per call: 151.22 µs.
    Polars function ms per call: 0.15 ms.
    
    RustyLab is 0.64x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 233.66 µs.
    RustyLab ms per call: 0.23 ms.
    
    Polars function µs per call: 144.84 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.62x slower.
    
    ======== Float32 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3663.96 µs.
    RustyLab ms per call: 3.66 ms.
    
    Polars function µs per call: 1304.07 µs.
    Polars function ms per call: 1.30 ms.
    
    RustyLab is 0.36x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 3250.73 µs.
    RustyLab ms per call: 3.25 ms.
    
    Polars function µs per call: 1936.21 µs.
    Polars function ms per call: 1.94 ms.
    
    RustyLab is 0.60x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 1119.35 µs.
    RustyLab ms per call: 1.12 ms.
    
    Polars function µs per call: 74.79 µs.
    Polars function ms per call: 0.07 ms.
    
    RustyLab is 0.07x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 667.69 µs.
    RustyLab ms per call: 0.67 ms.
    
    Polars function µs per call: 72.03 µs.
    Polars function ms per call: 0.07 ms.
    
    RustyLab is 0.11x slower.
    
    ======== Int32 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2600.95 µs.
    RustyLab ms per call: 2.60 ms.
    
    Polars function µs per call: 1189.19 µs.
    Polars function ms per call: 1.19 ms.
    
    RustyLab is 0.46x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2251.33 µs.
    RustyLab ms per call: 2.25 ms.
    
    Polars function µs per call: 1058.61 µs.
    Polars function ms per call: 1.06 ms.
    
    RustyLab is 0.47x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 1058.40 µs.
    RustyLab ms per call: 1.06 ms.
    
    Polars function µs per call: 35.15 µs.
    Polars function ms per call: 0.04 ms.
    
    RustyLab is 0.03x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 714.75 µs.
    RustyLab ms per call: 0.71 ms.
    
    Polars function µs per call: 33.06 µs.
    Polars function ms per call: 0.03 ms.
    
    RustyLab is 0.05x slower.
    
    ======== Int64 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2117.98 µs.
    RustyLab ms per call: 2.12 ms.
    
    Polars function µs per call: 1456.07 µs.
    Polars function ms per call: 1.46 ms.
    
    RustyLab is 0.69x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 1738.80 µs.
    RustyLab ms per call: 1.74 ms.
    
    Polars function µs per call: 1365.37 µs.
    Polars function ms per call: 1.37 ms.
    
    RustyLab is 0.79x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 89.61 µs.
    RustyLab ms per call: 0.09 ms.
    
    Polars function µs per call: 88.30 µs.
    Polars function ms per call: 0.09 ms.
    
    RustyLab is 0.99x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 124.22 µs.
    RustyLab ms per call: 0.12 ms.
    
    Polars function µs per call: 84.05 µs.
    Polars function ms per call: 0.08 ms.
    
    RustyLab is 0.68x slower.
    
    ======== Int128 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3421.65 µs.
    RustyLab ms per call: 3.42 ms.
    
    Polars function µs per call: 3022.71 µs.
    Polars function ms per call: 3.02 ms.
    
    RustyLab is 0.88x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2912.14 µs.
    RustyLab ms per call: 2.91 ms.
    
    Polars function µs per call: 2952.02 µs.
    Polars function ms per call: 2.95 ms.
    
    RustyLab is 1.01x quicker.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 159.41 µs.
    RustyLab ms per call: 0.16 ms.
    
    Polars function µs per call: 337.58 µs.
    Polars function ms per call: 0.34 ms.
    
    RustyLab is 2.12x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 161.95 µs.
    RustyLab ms per call: 0.16 ms.
    
    Polars function µs per call: 412.07 µs.
    Polars function ms per call: 0.41 ms.
    
    RustyLab is 2.54x quicker.
    
    ======== List of integers past 2**53 ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 22860.83 µs.
    RustyLab ms per call: 22.86 ms.
    
    Polars function µs per call: 10249.37 µs.
    Polars function ms per call: 10.25 ms.
    
    RustyLab is 0.45x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 20916.47 µs.
    RustyLab ms per call: 20.92 ms.
    
    Polars function µs per call: 10844.66 µs.
    Polars function ms per call: 10.84 ms.
    
    RustyLab is 0.52x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 17182.96 µs.
    RustyLab ms per call: 17.18 ms.
    
    Polars function µs per call: 8866.19 µs.
    Polars function ms per call: 8.87 ms.
    
    RustyLab is 0.52x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 16412.70 µs.
    RustyLab ms per call: 16.41 ms.
    
    Polars function µs per call: 9103.41 µs.
    Polars function ms per call: 9.10 ms.
    
    RustyLab is 0.55x slower.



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
    
    RustyLab µs per call: 3140.32 µs.
    RustyLab ms per call: 3.14 ms.
    
    Polars function µs per call: 1447.96 µs.
    Polars function ms per call: 1.45 ms.
    
    RustyLab is 0.46x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2771.56 µs.
    RustyLab ms per call: 2.77 ms.
    
    Polars function µs per call: 1897.39 µs.
    Polars function ms per call: 1.90 ms.
    
    RustyLab is 0.68x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 157.56 µs.
    RustyLab ms per call: 0.16 ms.
    
    Polars function µs per call: 140.67 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.89x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 176.48 µs.
    RustyLab ms per call: 0.18 ms.
    
    Polars function µs per call: 143.92 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.82x slower.
    
    ======== sorted ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 2937.66 µs.
    RustyLab ms per call: 2.94 ms.
    
    Polars function µs per call: 1195.80 µs.
    Polars function ms per call: 1.20 ms.
    
    RustyLab is 0.41x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2745.81 µs.
    RustyLab ms per call: 2.75 ms.
    
    Polars function µs per call: 2024.56 µs.
    Polars function ms per call: 2.02 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 180.47 µs.
    RustyLab ms per call: 0.18 ms.
    
    Polars function µs per call: 177.16 µs.
    Polars function ms per call: 0.18 ms.
    
    RustyLab is 0.98x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 151.88 µs.
    RustyLab ms per call: 0.15 ms.
    
    Polars function µs per call: 147.61 µs.
    Polars function ms per call: 0.15 ms.
    
    RustyLab is 0.97x slower.
    
    ======== sorted (flag set) ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 18.53 µs.
    RustyLab ms per call: 0.02 ms.
    
    Polars function µs per call: 0.41 µs.
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.02x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 16.85 µs.
    RustyLab ms per call: 0.02 ms.
    
    Polars function µs per call: 0.24 µs.
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.01x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 14.09 µs.
    RustyLab ms per call: 0.01 ms.
    
    Polars function µs per call: 0.21 µs.
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.02x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 13.85 µs.
    RustyLab ms per call: 0.01 ms.
    
    Polars function µs per call: 0.26 µs.
    Polars function ms per call: 0.00 ms.
    
    RustyLab is 0.02x slower.
    
    ======== reversed ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3769.30 µs.
    RustyLab ms per call: 3.77 ms.
    
    Polars function µs per call: 1979.62 µs.
    Polars function ms per call: 1.98 ms.
    
    RustyLab is 0.53x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2797.87 µs.
    RustyLab ms per call: 2.80 ms.
    
    Polars function µs per call: 1856.49 µs.
    Polars function ms per call: 1.86 ms.
    
    RustyLab is 0.66x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 143.08 µs.
    RustyLab ms per call: 0.14 ms.
    
    Polars function µs per call: 144.09 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 1.01x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 156.65 µs.
    RustyLab ms per call: 0.16 ms.
    
    Polars function µs per call: 152.15 µs.
    Polars function ms per call: 0.15 ms.
    
    RustyLab is 0.97x slower.
    
    ======== organ pipe ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3809.66 µs.
    RustyLab ms per call: 3.81 ms.
    
    Polars function µs per call: 1972.86 µs.
    Polars function ms per call: 1.97 ms.
    
    RustyLab is 0.52x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 4427.74 µs.
    RustyLab ms per call: 4.43 ms.
    
    Polars function µs per call: 2927.21 µs.
    Polars function ms per call: 2.93 ms.
    
    RustyLab is 0.66x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 118.85 µs.
    RustyLab ms per call: 0.12 ms.
    
    Polars function µs per call: 154.30 µs.
    Polars function ms per call: 0.15 ms.
    
    RustyLab is 1.30x quicker.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 144.62 µs.
    RustyLab ms per call: 0.14 ms.
    
    Polars function µs per call: 134.21 µs.
    Polars function ms per call: 0.13 ms.
    
    RustyLab is 0.93x slower.
    
    ======== few distinct ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3083.71 µs.
    RustyLab ms per call: 3.08 ms.
    
    Polars function µs per call: 1443.27 µs.
    Polars function ms per call: 1.44 ms.
    
    RustyLab is 0.47x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2887.23 µs.
    RustyLab ms per call: 2.89 ms.
    
    Polars function µs per call: 2142.60 µs.
    Polars function ms per call: 2.14 ms.
    
    RustyLab is 0.74x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 264.80 µs.
    RustyLab ms per call: 0.26 ms.
    
    Polars function µs per call: 140.50 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.53x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 215.86 µs.
    RustyLab ms per call: 0.22 ms.
    
    Polars function µs per call: 143.77 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.67x slower.
    
    ======== constant ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3376.03 µs.
    RustyLab ms per call: 3.38 ms.
    
    Polars function µs per call: 1907.63 µs.
    Polars function ms per call: 1.91 ms.
    
    RustyLab is 0.57x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2758.45 µs.
    RustyLab ms per call: 2.76 ms.
    
    Polars function µs per call: 2412.51 µs.
    Polars function ms per call: 2.41 ms.
    
    RustyLab is 0.87x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 161.91 µs.
    RustyLab ms per call: 0.16 ms.
    
    Polars function µs per call: 141.03 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.87x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 176.87 µs.
    RustyLab ms per call: 0.18 ms.
    
    Polars function µs per call: 139.41 µs.
    Polars function ms per call: 0.14 ms.
    
    RustyLab is 0.79x slower.
    
    ======== heavy tailed ========
    
    ---- Function 'quantile' ----
    
    RustyLab µs per call: 3156.78 µs.
    RustyLab ms per call: 3.16 ms.
    
    Polars function µs per call: 1535.64 µs.
    Polars function ms per call: 1.54 ms.
    
    RustyLab is 0.49x slower.
    
    ---- Function 'median' ----
    
    RustyLab µs per call: 2937.16 µs.
    RustyLab ms per call: 2.94 ms.
    
    Polars function µs per call: 2026.45 µs.
    Polars function ms per call: 2.03 ms.
    
    RustyLab is 0.69x slower.
    
    ---- Function 'min' ----
    
    RustyLab µs per call: 187.99 µs.
    RustyLab ms per call: 0.19 ms.
    
    Polars function µs per call: 134.58 µs.
    Polars function ms per call: 0.13 ms.
    
    RustyLab is 0.72x slower.
    
    ---- Function 'max' ----
    
    RustyLab µs per call: 147.59 µs.
    RustyLab ms per call: 0.15 ms.
    
    Polars function µs per call: 134.93 µs.
    Polars function ms per call: 0.13 ms.
    
    RustyLab is 0.91x slower.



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

def per_call_ms(fn):
    return timeit(fn, number = RUNS) / RUNS * 1_000

level_rows = []
for m in (1, 10, 100, 1_000, 10_000):
    qs = np.linspace(0, 1, m + 2)[1:-1].tolist()
    eager = rl.quantile(series, qs)
    for other in (rl.quantile(offset_lf, qs)["offset"].to_list(),
                  polars_levels(qs),
                  np.quantile(offset_np, qs).tolist()):
        assert all(math.isclose(x, y, rel_tol = 1e-6) for x, y in zip(eager, other))
    level_rows.append({
        "levels": m,
        "rustylab_series_ms": per_call_ms(lambda: rl.quantile(series, qs)),
        "rustylab_lazy_ms": per_call_ms(lambda: rl.quantile(offset_lf, qs)),
        "polars_sort_ms": per_call_ms(lambda: polars_levels(qs)),
        "numpy_ms": per_call_ms(lambda: np.quantile(offset_np, qs)),
    })

print(f"Number of runs: {RUNS}. Rows per call: {n:,}. Column: 'offset'.")
with pl.Config(tbl_rows = -1, float_precision = 2):
    print(pl.DataFrame(level_rows))
```

    Number of runs: 5. Rows per call: 1,000,000. Column: 'offset'.
    shape: (5, 5)
    ┌────────┬────────────────────┬──────────────────┬────────────────┬──────────┐
    │ levels ┆ rustylab_series_ms ┆ rustylab_lazy_ms ┆ polars_sort_ms ┆ numpy_ms │
    │ ---    ┆ ---                ┆ ---              ┆ ---            ┆ ---      │
    │ i64    ┆ f64                ┆ f64              ┆ f64            ┆ f64      │
    ╞════════╪════════════════════╪══════════════════╪════════════════╪══════════╡
    │ 1      ┆ 2.96               ┆ 11.67            ┆ 5.84           ┆ 9.27     │
    │ 10     ┆ 4.96               ┆ 11.32            ┆ 4.15           ┆ 19.13    │
    │ 100    ┆ 7.00               ┆ 12.24            ┆ 4.58           ┆ 30.09    │
    │ 1000   ┆ 7.23               ┆ 12.90            ┆ 4.20           ┆ 42.44    │
    │ 10000  ┆ 8.99               ┆ 16.83            ┆ 7.56           ┆ 59.01    │
    └────────┴────────────────────┴──────────────────┴────────────────┴──────────┘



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
    │ normal f64            ┆ 1      ┆ 2      ┆ 0.206   │
    │ normal f64            ┆ 99     ┆ 3      ┆ 1.123   │
    │ normal f64            ┆ 1000   ┆ 3      ┆ 1.368   │
    │ prices in [100; 200)  ┆ 1      ┆ 2      ┆ 0.226   │
    │ prices in [100; 200)  ┆ 99     ┆ 3      ┆ 0.610   │
    │ prices in [100; 200)  ┆ 1000   ┆ 3      ┆ 0.713   │
    │ ns timestamps, 1 year ┆ 1      ┆ 2      ┆ 0.144   │
    │ ns timestamps, 1 year ┆ 99     ┆ 3      ┆ 1.136   │
    │ ns timestamps, 1 year ┆ 1000   ┆ 3      ┆ 1.337   │
    │ row numbers           ┆ 1      ┆ 3      ┆ 0.121   │
    │ row numbers           ┆ 99     ┆ 3      ┆ 0.257   │
    │ row numbers           ┆ 1000   ┆ 3      ┆ 0.415   │
    │ small integers        ┆ 1      ┆ 2      ┆ 0.093   │
    │ small integers        ┆ 99     ┆ 2      ┆ 0.094   │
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
    │ rustylab median, LazyFrame ┆ 16.3          │
    │ rustylab median, Series    ┆ 165.5         │
    │ polars median, streaming   ┆ 172.4         │
    │ polars median, in-memory   ┆ 163.1         │
    │ numpy median               ┆ 321.6         │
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
            ))
```

    shape: (25, 4)
    ┌────────────────────────────┬─────────────────────┬───────────────────┬──────────────┐
    │ input                      ┆ rustylab_ms (total) ┆ polars_ms (total) ┆ median ratio │
    │ ---                        ┆ ---                 ┆ ---               ┆ ---          │
    │ str                        ┆ f64                 ┆ f64               ┆ f64          │
    ╞════════════════════════════╪═════════════════════╪═══════════════════╪══════════════╡
    │ overhead                   ┆ 0.01                ┆ 0.00              ┆ 0.23         │
    │ list                       ┆ 173.39              ┆ 125.42            ┆ 0.73         │
    │ series                     ┆ 8.65                ┆ 5.06              ┆ 0.72         │
    │ dataframe                  ┆ 15.02               ┆ 10.11             ┆ 0.78         │
    │ lazyframe                  ┆ 37.58               ┆ 10.08             ┆ 0.27         │
    │ lazyframe (streaming)      ┆ 38.31               ┆ 27.41             ┆ 0.37         │
    │ wide dataframe             ┆ 87.59               ┆ 49.89             ┆ 0.65         │
    │ wide lazyframe (streaming) ┆ 388.41              ┆ 18108.45          ┆ 0.45         │
    │ expression (select)        ┆ 17.28               ┆ 10.17             ┆ 0.50         │
    │ expression (group_by)      ┆ 88.88               ┆ 25.76             ┆ 0.29         │
    │ kind: 10% nulls            ┆ 6.99                ┆ 9.42              ┆ 1.15         │
    │ kind: 100 chunks           ┆ 6.79                ┆ 8.81              ┆ 0.96         │
    │ kind: Float32              ┆ 8.70                ┆ 3.39              ┆ 0.23         │
    │ kind: Int32                ┆ 6.63                ┆ 2.32              ┆ 0.25         │
    │ kind: Int64                ┆ 4.07                ┆ 2.99              ┆ 0.74         │
    │ kind: Int128               ┆ 6.66                ┆ 6.72              ┆ 1.57         │
    │ kind: list past 2**53      ┆ 77.37               ┆ 39.06             ┆ 0.52         │
    │ shape: random              ┆ 6.25                ┆ 3.63              ┆ 0.75         │
    │ shape: sorted              ┆ 6.02                ┆ 3.55              ┆ 0.85         │
    │ shape: sorted (flag set)   ┆ 0.06                ┆ 0.00              ┆ 0.02         │
    │ shape: reversed            ┆ 6.87                ┆ 4.13              ┆ 0.82         │
    │ shape: organ pipe          ┆ 8.50                ┆ 5.19              ┆ 0.79         │
    │ shape: few distinct        ┆ 6.45                ┆ 3.87              ┆ 0.60         │
    │ shape: constant            ┆ 6.47                ┆ 4.60              ┆ 0.83         │
    │ shape: heavy tailed        ┆ 6.43                ┆ 3.83              ┆ 0.70         │
    └────────────────────────────┴─────────────────────┴───────────────────┴──────────────┘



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
            ))
```

    shape: (9, 5)
    ┌──────────┬───────┬─────────────────────┬───────────────────┬──────────────┐
    │ function ┆ tests ┆ rustylab_ms (total) ┆ polars_ms (total) ┆ median ratio │
    │ ---      ┆ ---   ┆ ---                 ┆ ---               ┆ ---          │
    │ str      ┆ u32   ┆ f64                 ┆ f64               ┆ f64          │
    ╞══════════╪═══════╪═════════════════════╪═══════════════════╪══════════════╡
    │ mean     ┆ 10    ┆ 73.60               ┆ 36.28             ┆ 0.33         │
    │ len      ┆ 9     ┆ 54.50               ┆ 28.06             ┆ 0.40         │
    │ sum      ┆ 9     ┆ 73.25               ┆ 36.48             ┆ 0.37         │
    │ var      ┆ 9     ┆ 97.38               ┆ 40.13             ┆ 0.36         │
    │ std      ┆ 9     ┆ 96.45               ┆ 40.08             ┆ 0.37         │
    │ quantile ┆ 24    ┆ 228.77              ┆ 17899.75          ┆ 0.52         │
    │ median   ┆ 24    ┆ 227.26              ┆ 295.08            ┆ 0.73         │
    │ min      ┆ 24    ┆ 84.69               ┆ 49.06             ┆ 0.72         │
    │ max      ┆ 24    ┆ 83.48               ┆ 48.95             ┆ 0.70         │
    └──────────┴───────┴─────────────────────┴───────────────────┴──────────────┘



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
```

    On average, RustyLab is 0.50x slower than alternative module(s).
    RustyLab was slower in 128 out of 142 individual tests (90.1%).

