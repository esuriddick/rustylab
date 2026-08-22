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
import math
import polars as pl
from rustylab import misc as rl, stats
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
    Benchmark execution: 22 August 2026 (11:42:44) (Timezone: GMT)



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
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    Python's native function µs per call: 0.11 µs.
    Python's native function ms per call: 0.00 ms.
    
    RustyLab is 0.52x slower.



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
    
    RustyLab µs per call: 1580.77 µs.
    RustyLab ms per call: 1.58 ms.
    
    Python's native function µs per call: 15804.78 µs.
    Python's native function ms per call: 15.80 ms.
    
    RustyLab is 10.00x quicker.
    
    ---- Column 'spread' ----
    
    RustyLab µs per call: 7734.03 µs.
    RustyLab ms per call: 7.73 ms.
    
    Python's native function µs per call: 42530.55 µs.
    Python's native function ms per call: 42.53 ms.
    
    RustyLab is 5.50x quicker.
    
    ---- Column 'cancel' ----
    
    RustyLab µs per call: 558.10 µs.
    RustyLab ms per call: 0.56 ms.
    
    Python's native function µs per call: 6620.14 µs.
    Python's native function ms per call: 6.62 ms.
    
    RustyLab is 11.86x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - OVERVIEW
#-----------------------------------------------------------------------------#
ratio = np.mean(benchmark_results)
if ratio < 1:
    print(f"On average, RustyLab is {ratio:.2f}x slower than alternative module(s).")
else:
    print(f"On average, RustyLab is {ratio:.2f}x quicker than alternative module(s).")

n_total = len(benchmark_results)
n_slower = sum(r < 1 for r in benchmark_results)
print(f"RustyLab was slower in {n_slower} out of {n_total} individual tests ({n_slower/n_total:.1%}).")
```

    On average, RustyLab is 6.97x quicker than alternative module(s).
    RustyLab was slower in 1 out of 4 individual tests (25.0%).

