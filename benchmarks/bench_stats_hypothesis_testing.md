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
import polars as pl
from rustylab import expr
from rustylab import stats as rl
import scipy
from scipy import stats as sc
```


```python
current_date_and_time = datetime.now(ZoneInfo("GMT"))
timezone_name = current_date_and_time.tzinfo.key 
datetime_now_formatted = current_date_and_time.strftime("%d %B %Y (%H:%M:%S)")
print(f"Username: {getpass.getuser()}")
print(f"Operating System: {platform.system()}")
print(f"Python version: {sys.version_info.major}.{sys.version_info.minor}")
print(f"SciPy version: {scipy.__version__}")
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
    SciPy version: 1.18.1
    NumPy version: 2.5.5
    Polars version: 1.44.2
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 21 December 2026 (15:39:46) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION TTEST_1SAMP - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
RUNS = 100
n = 1_000_000
i = pl.int_range(0, n, dtype = pl.Int64)
df = pl.DataFrame({
    "ttest_1_samp": rl.norm.rvs(size = n, random_state = 101),
})

print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")
series = df["ttest_1_samp"]

# Hoisted out of the timing: converting the column would otherwise dominate it.
values = series.to_numpy()

# Without Confidence Intervals
rustylab_time_per_call = timeit(lambda: rl.ttest_1samp(series, 0), number = RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.ttest_1samp(values, 0), number = RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# With Confidence Intervals
rustylab_time_per_call = timeit(lambda: rl.ttest_1samp(series, 0, 0.95), number = RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.ttest_1samp(values, 0).confidence_interval(0.95), number = RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100. Rows per call: 1,000,000.
    
    RustyLab µs per call: 953.57 µs.
    RustyLab ms per call: 0.95 ms.
    
    SciPy function function µs per call: 3441.57 µs.
    SciPy function function ms per call: 3.44 ms.
    
    RustyLab is 3.61x quicker.
    
    RustyLab µs per call: 825.03 µs.
    RustyLab ms per call: 0.83 ms.
    
    SciPy function function µs per call: 3114.52 µs.
    SciPy function function ms per call: 3.11 ms.
    
    RustyLab is 3.78x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION TTEST_1SAMP - EXPRESSION - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
# The plugin is called once per group, so group_by measures per-call overhead as much as the
# test, and the sweep over group sizes shows where one gives way to the other. SciPy needs no
# query for equal-sized groups: one call along axis 1 of a 2-D array.
def rustylab_ttest(frame, *args):
    return frame.select(expr.stats.ttest_1samp("x", *args).alias("t")).unnest("t")

def rustylab_ttest_by_group(frame, *args):
    return frame.group_by("g").agg(expr.stats.ttest_1samp("x", *args).alias("t")).sort("g").unnest("t")

def agree_test(r, s):
    return np.allclose(r["statistic"].to_numpy(), s.statistic) and np.allclose(r["pvalue"].to_numpy(), s.pvalue)

def agree_interval(r, s):
    return np.allclose(r["ci_lower"].to_numpy(), s.low) and np.allclose(r["ci_upper"].to_numpy(), s.high)

whole = pl.DataFrame({"x": series})
cases = {
    "select, without CI": (
        lambda: rustylab_ttest(whole, 0),
        lambda: sc.ttest_1samp(values, 0),
        agree_test, 20,
    ),
    "select, with CI": (
        lambda: rustylab_ttest(whole, 0, 0.95),
        lambda: sc.ttest_1samp(values, 0).confidence_interval(0.95),
        agree_interval, 20,
    ),
}
for rows in (10, 100, 1_000, 10_000):
    n_groups = n // rows
    # Default arguments pin this iteration's frame and array inside each lambda.
    frame = pl.DataFrame({"x": series, "g": np.repeat(np.arange(n_groups), rows)})
    # Hoisted out of the timing, as above.
    grouped = values.reshape(n_groups, rows)
    runs = 5 if rows == 10 else 20
    cases[f"group_by, {n_groups:,} groups of {rows:,}, without CI"] = (
        lambda f = frame: rustylab_ttest_by_group(f, 0),
        lambda g = grouped: sc.ttest_1samp(g, 0, axis = 1),
        agree_test, runs,
    )
    cases[f"group_by, {n_groups:,} groups of {rows:,}, with CI"] = (
        lambda f = frame: rustylab_ttest_by_group(f, 0, 0.95),
        lambda g = grouped: sc.ttest_1samp(g, 0, axis = 1).confidence_interval(0.95),
        agree_interval, runs,
    )
print(f"Rows per call: {n:,}.")

for label, (rustylab_fn, scipy_fn, agree, RUNS) in cases.items():
    # Doubles as a correctness check, and warms both before the first run.
    assert agree(rustylab_fn(), scipy_fn()), label

    rustylab_time_per_call = timeit(rustylab_fn, number = RUNS) / RUNS
    alt_func_time_per_call = timeit(scipy_fn, number = RUNS) / RUNS

    print(f"---- Expression ({label}) ----")
    print(f"Number of runs: {RUNS}.")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Rows per call: 1,000,000.
    ---- Expression (select, without CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1211.83 µs.
    RustyLab ms per call: 1.21 ms.
    
    SciPy function µs per call: 3329.02 µs.
    SciPy function ms per call: 3.33 ms.
    
    RustyLab is 2.75x quicker.
    
    ---- Expression (select, with CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1103.06 µs.
    RustyLab ms per call: 1.10 ms.
    
    SciPy function µs per call: 3451.00 µs.
    SciPy function ms per call: 3.45 ms.
    
    RustyLab is 3.13x quicker.
    
    ---- Expression (group_by, 100,000 groups of 10, without CI) ----
    Number of runs: 5.
    
    RustyLab µs per call: 331435.44 µs.
    RustyLab ms per call: 331.44 ms.
    
    SciPy function µs per call: 30417.72 µs.
    SciPy function ms per call: 30.42 ms.
    
    RustyLab is 0.09x slower.
    
    ---- Expression (group_by, 100,000 groups of 10, with CI) ----
    Number of runs: 5.
    
    RustyLab µs per call: 379626.15 µs.
    RustyLab ms per call: 379.63 ms.
    
    SciPy function µs per call: 85993.77 µs.
    SciPy function ms per call: 85.99 ms.
    
    RustyLab is 0.23x slower.
    
    ---- Expression (group_by, 10,000 groups of 100, without CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 42369.33 µs.
    RustyLab ms per call: 42.37 ms.
    
    SciPy function µs per call: 9159.30 µs.
    SciPy function ms per call: 9.16 ms.
    
    RustyLab is 0.22x slower.
    
    ---- Expression (group_by, 10,000 groups of 100, with CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 47769.82 µs.
    RustyLab ms per call: 47.77 ms.
    
    SciPy function µs per call: 15669.02 µs.
    SciPy function ms per call: 15.67 ms.
    
    RustyLab is 0.33x slower.
    
    ---- Expression (group_by, 1,000 groups of 1,000, without CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 10225.34 µs.
    RustyLab ms per call: 10.23 ms.
    
    SciPy function µs per call: 7397.81 µs.
    SciPy function ms per call: 7.40 ms.
    
    RustyLab is 0.72x slower.
    
    ---- Expression (group_by, 1,000 groups of 1,000, with CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 10951.75 µs.
    RustyLab ms per call: 10.95 ms.
    
    SciPy function µs per call: 8252.77 µs.
    SciPy function ms per call: 8.25 ms.
    
    RustyLab is 0.75x slower.
    
    ---- Expression (group_by, 100 groups of 10,000, without CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 6278.55 µs.
    RustyLab ms per call: 6.28 ms.
    
    SciPy function µs per call: 7042.67 µs.
    SciPy function ms per call: 7.04 ms.
    
    RustyLab is 1.12x quicker.
    
    ---- Expression (group_by, 100 groups of 10,000, with CI) ----
    Number of runs: 20.
    
    RustyLab µs per call: 6451.56 µs.
    RustyLab ms per call: 6.45 ms.
    
    SciPy function µs per call: 7095.90 µs.
    SciPy function ms per call: 7.10 ms.
    
    RustyLab is 1.10x quicker.
    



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

    On average, RustyLab is 0.84x slower than alternative module(s).
    RustyLab was slower in 6 out of 12 individual tests (50.0%).

