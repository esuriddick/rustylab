```python
#-----------------------------------------------------------------------------#
# ---- NATIVE MODULES
#-----------------------------------------------------------------------------#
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
from rustylab import stats as rl
from scipy import stats as sc
```


```python
current_date_and_time = datetime.now(ZoneInfo("GMT"))
timezone_name = current_date_and_time.tzinfo.key 
datetime_now_formatted = current_date_and_time.strftime("%d %B %Y (%H:%M:%S)")
print(f"Username: {getpass.getuser()}")
print(f"Operating System: {platform.system()}")
print(f"Python version: {sys.version_info.major}.{sys.version_info.minor}")
print(f"Benchmark execution: {datetime_now_formatted} (Timezone: {timezone_name})")
```

    Username: esuriddick
    Operating System: Linux
    Python version: 3.12
    Benchmark execution: 31 October 2026 (10:06:09) (Timezone: GMT)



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
    
    RustyLab µs per call: 1031.56 µs.
    RustyLab ms per call: 1.03 ms.
    
    SciPy function function µs per call: 4873.13 µs.
    SciPy function function ms per call: 4.87 ms.
    
    RustyLab is 4.72x quicker.
    
    RustyLab µs per call: 808.30 µs.
    RustyLab ms per call: 0.81 ms.
    
    SciPy function function µs per call: 4765.04 µs.
    SciPy function function ms per call: 4.77 ms.
    
    RustyLab is 5.90x quicker.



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

    On average, RustyLab is 5.28x quicker than alternative module(s).
    RustyLab was slower in 0 out of 2 individual tests (0.0%).

