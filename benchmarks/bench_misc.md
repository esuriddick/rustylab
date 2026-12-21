```python
#-----------------------------------------------------------------------------#
# ---- NATIVE MODULES
#-----------------------------------------------------------------------------#
import os
import platform
import sys
import getpass
from timeit import timeit
from datetime import datetime
from zoneinfo import ZoneInfo

#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import numpy as np
import math
import polars as pl
from rustylab import expr, misc as rl, stats
```


```python
current_date_and_time = datetime.now(ZoneInfo("GMT"))
timezone_name = current_date_and_time.tzinfo.key 
datetime_now_formatted = current_date_and_time.strftime("%d %B %Y (%H:%M:%S)")
print(f"Username: {getpass.getuser()}")
print(f"Operating System: {platform.system()}")
print(f"Python version: {sys.version_info.major}.{sys.version_info.minor}")
print(f"NumPy version: {np.__version__}")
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
    NumPy version: 2.5.5
    Polars version: 1.44.2
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 21 December 2026 (14:38:59) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION FSUM - CALL OVERHEAD
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.fsum([0.1, 0.2, 0.3]), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: math.fsum([0.1, 0.2, 0.3]), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nPython's native function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"Python's native function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    Python's native function µs per call: 0.10 µs.
    Python's native function ms per call: 0.00 ms.
    
    RustyLab is 0.39x slower.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION FSUM - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100
n = 1_000_000
i = pl.int_range(0, n, dtype = pl.Int64)
df = pl.DataFrame({
    # Well conditioned: one exponent, partials stay at ~2 - fsum's best case
    "well": stats.norm.rvs(size = n, random_state = 0),

    # Spread over 200 binades: more partials survive, so more work per element
    "spread": stats.norm.rvs(size = n, random_state = 1) * pl.select(
        (pl.lit(2.0) ** ((i % 200) - 100)).alias("s")
    )["s"],

    # Catastrophic cancellation: the naive sum is wrong, fsum is not
    "cancel": pl.select(
        pl.when(i % 4 == 0).then(1e100)
          .when(i % 4 == 2).then(-1e100)
          .otherwise(1.0).alias("c")
    )["c"]
})

print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for column in df.columns:
    series = df[column]

    # Hoisted out of the timing: converting the column would otherwise dominate it.
    # Doubles as a correctness check, and warms both functions before the first run.
    values = series.to_list()
    assert rl.fsum(series) == math.fsum(values)

    rustylab_time_per_call = timeit(lambda: rl.fsum(series), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: math.fsum(values), number = RUNS) / RUNS

    print(f"\n---- Column '{column}' ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nPython's native function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"Python's native function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100. Rows per call: 1,000,000.
    
    ---- Column 'well' ----
    
    RustyLab µs per call: 283.75 µs.
    RustyLab ms per call: 0.28 ms.
    
    Python's native function µs per call: 14542.07 µs.
    Python's native function ms per call: 14.54 ms.
    
    RustyLab is 51.25x quicker.
    
    ---- Column 'spread' ----
    
    RustyLab µs per call: 278.19 µs.
    RustyLab ms per call: 0.28 ms.
    
    Python's native function µs per call: 41914.19 µs.
    Python's native function ms per call: 41.91 ms.
    
    RustyLab is 150.67x quicker.
    
    ---- Column 'cancel' ----
    
    RustyLab µs per call: 246.65 µs.
    RustyLab ms per call: 0.25 ms.
    
    Python's native function µs per call: 6555.82 µs.
    Python's native function ms per call: 6.56 ms.
    
    RustyLab is 26.58x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- CLASS FSUM - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
# Python has no online exact sum, so the reference is the recipe math.fsum itself is built
# on: Shewchuk's partials, kept in a list and updated one value at a time.
class PythonFsum:
    def __init__(self):
        self.partials = []

    def update(self, x):
        i = 0
        for y in self.partials:
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo:
                self.partials[i] = lo
                i += 1
            x = hi
        self.partials[i:] = [x]

    def extend(self, values):
        for v in values:
            self.update(v)

    def merge(self, other):
        self.extend(other.partials)

    def value(self):
        return math.fsum(self.partials)

n = 1_000_000
series = stats.norm.rvs(size = n, random_state = 0)
values = series.to_list()

# 100 batches of 10,000, as a stream would deliver them; each side gets its native type
batches = [series.slice(i, 10_000) for i in range(0, n, 10_000)]
batch_lists = [b.to_list() for b in batches]

def run_update(accumulator):
    acc = accumulator()
    for v in values[:100_000]:
        acc.update(v)
    return acc.value()

def run_stream(accumulator, chunks):
    # A running readout: the total after every batch
    acc = accumulator()
    totals = []
    for chunk in chunks:
        acc.extend(chunk)
        totals.append(acc.value())
    return totals

def run_merge(parts, accumulator):
    acc = accumulator()
    for part in parts:
        acc.merge(part)
    return acc.value()

rl_parts, py_parts = [], []
for b, l in zip(batches, batch_lists):
    rl_part, py_part = rl.Fsum(), PythonFsum()
    rl_part.extend(b)
    py_part.extend(l)
    rl_parts.append(rl_part)
    py_parts.append(py_part)

cases = {
    "update, 100,000 values one at a time": (lambda: run_update(rl.Fsum), lambda: run_update(PythonFsum), 20),
    "extend and value, 100 batches of 10,000": (lambda: run_stream(rl.Fsum, batches), lambda: run_stream(PythonFsum, batch_lists), 5),
    "merge, 100 partial sums": (lambda: run_merge(rl_parts, rl.Fsum), lambda: run_merge(py_parts, PythonFsum), 100),
}
for label, (rustylab_fn, python_fn, RUNS) in cases.items():
    # Doubles as a correctness check, and warms both before the first run.
    assert rustylab_fn() == python_fn()

    rustylab_time_per_call = timeit(rustylab_fn, number = RUNS) / RUNS
    alt_func_time_per_call = timeit(python_fn, number = RUNS) / RUNS

    print(f"---- Fsum: {label} ----")
    print(f"Number of runs: {RUNS}.")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nPython's native recipe µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"Python's native recipe ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- Fsum: update, 100,000 values one at a time ----
    Number of runs: 20.
    
    RustyLab µs per call: 4964.88 µs.
    RustyLab ms per call: 4.96 ms.
    
    Python's native recipe µs per call: 54345.83 µs.
    Python's native recipe ms per call: 54.35 ms.
    
    RustyLab is 10.95x quicker.
    
    ---- Fsum: extend and value, 100 batches of 10,000 ----
    Number of runs: 5.
    
    RustyLab µs per call: 2861.01 µs.
    RustyLab ms per call: 2.86 ms.
    
    Python's native recipe µs per call: 646275.88 µs.
    Python's native recipe ms per call: 646.28 ms.
    
    RustyLab is 225.89x quicker.
    
    ---- Fsum: merge, 100 partial sums ----
    Number of runs: 100.
    
    RustyLab µs per call: 4.55 µs.
    RustyLab ms per call: 0.00 ms.
    
    Python's native recipe µs per call: 146.50 µs.
    Python's native recipe ms per call: 0.15 ms.
    
    RustyLab is 32.21x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION FSUM - EXPRESSION - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
# `rustylab.expr.misc.fsum` against what a Polars user writes for an exact sum in a query:
# `map_batches` with math.fsum (Polars' own `sum` does not round once).
RUNS = 10
df = pl.DataFrame({"x": series, "g": np.repeat(np.arange(1_000), 1_000)})
small = pl.DataFrame({"x": series, "g": np.repeat(np.arange(100_000), 10)})
exact_sum = lambda s: pl.Series([math.fsum(s.to_list())])

cases = {
    "select": (
        lambda: df.select(expr.misc.fsum("x")),
        lambda: df.select(pl.col("x").map_batches(exact_sum, return_dtype = pl.Float64, returns_scalar = True)),
    ),
    "group_by, 1,000 groups of 1,000": (
        lambda: df.group_by("g").agg(expr.misc.fsum("x")).sort("g"),
        lambda: df.group_by("g").agg(pl.col("x").map_batches(exact_sum, return_dtype = pl.Float64, returns_scalar = True)).sort("g"),
    ),
    # Short groups: the plugin's fixed cost per call, against Python's per group.
    "group_by, 100,000 groups of 10": (
        lambda: small.group_by("g").agg(expr.misc.fsum("x")).sort("g"),
        lambda: small.group_by("g").agg(pl.col("x").map_batches(exact_sum, return_dtype = pl.Float64, returns_scalar = True)).sort("g"),
    ),
}
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for label, (rustylab_fn, python_fn) in cases.items():
    # Doubles as a correctness check, and warms both before the first run.
    assert rustylab_fn()["x"].to_list() == python_fn()["x"].to_list()

    rustylab_time_per_call = timeit(rustylab_fn, number = RUNS) / RUNS
    alt_func_time_per_call = timeit(python_fn, number = RUNS) / RUNS

    print(f"---- Expression ({label}) ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nPython's native function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"Python's native function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 10. Rows per call: 1,000,000.
    ---- Expression (select) ----
    
    RustyLab µs per call: 381.38 µs.
    RustyLab ms per call: 0.38 ms.
    
    Python's native function µs per call: 32734.15 µs.
    Python's native function ms per call: 32.73 ms.
    
    RustyLab is 85.83x quicker.
    
    ---- Expression (group_by, 1,000 groups of 1,000) ----
    
    RustyLab µs per call: 7091.67 µs.
    RustyLab ms per call: 7.09 ms.
    
    Python's native function µs per call: 47511.93 µs.
    Python's native function ms per call: 47.51 ms.
    
    RustyLab is 6.70x quicker.
    
    ---- Expression (group_by, 100,000 groups of 10) ----
    
    RustyLab µs per call: 76034.69 µs.
    RustyLab ms per call: 76.03 ms.
    
    Python's native function µs per call: 1495870.09 µs.
    Python's native function ms per call: 1495.87 ms.
    
    RustyLab is 19.67x quicker.
    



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

    On average, RustyLab is 24.32x quicker than alternative module(s).
    RustyLab was slower in 1 out of 10 individual tests (10.0%).

