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
import rustylab.stats as rl
import scipy
import scipy.stats as sc
from rustylab import expr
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
    NumPy version: 2.5.2
    Polars version: 1.43.2
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 15 December 2026 (11:00:29) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- BERNOULLI DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.bernoulli.rvs(0.5, size = 100000), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.rvs(0.5, size = 100000), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PMF
rustylab_time_per_call = timeit(lambda: rl.bernoulli.pmf(1, 0.1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.pmf(1, 0.1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.bernoulli.cdf(1, 0.1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.cdf(1, 0.1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.bernoulli.sf(0, 0.1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.sf(0, 0.1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.bernoulli.ppf(0.8125, 0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.ppf(0.8125, 0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.bernoulli.isf(0.8125, 0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.isf(0.8125, 0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.bernoulli.median(0.725), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.median(0.725), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.bernoulli.mean(0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.mean(0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.bernoulli.var(0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.var(0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.bernoulli.std(0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.std(0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CONFIDENCE INTERVAL
rustylab_time_per_call = timeit(lambda: rl.bernoulli.interval(0.90, 0.75), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.interval(0.90, 0.75), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 73.16 µs.
    RustyLab ms per call: 0.07 ms.
    
    SciPy function µs per call: 1391.37 µs.
    SciPy function ms per call: 1.39 ms.
    
    RustyLab is 19.02x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.78 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 187.03x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 12.86 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 121.01x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.97 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 228.56x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.93 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 226.42x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.28 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 264.65x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.85 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 278.41x quicker.
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.99 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 111.89x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.47 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 135.34x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.47 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 166.50x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 52.99 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 413.21x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- BETA DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.beta.rvs(2, 5, 1, 2, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.rvs(2, 5, 1, 2, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PDF
rustylab_time_per_call = timeit(lambda: rl.beta.pdf(0.5, 2, 3), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.pdf(0.5, 2, 3), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.beta.cdf(0.5, 2, 3), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.cdf(0.5, 2, 3), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.beta.sf(0.5, 2, 3), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.sf(0.5, 2, 3), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.beta.ppf(0.5, 2, 3), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.ppf(0.5, 2, 3), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.beta.isf(0.5, 2, 3), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.isf(0.5, 2, 3), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.beta.median(2.0, 3.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.median(2.0, 3.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.beta.mean(2.0, 3.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.mean(2.0, 3.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.beta.var(2.0, 3.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.var(2.0, 3.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.beta.std(2.0, 3.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.std(2.0, 3.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# INTERVAL
rustylab_time_per_call = timeit(lambda: rl.beta.interval(0.95, 2.0, 3.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta.interval(0.95, 2.0, 3.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 567.74 µs.
    RustyLab ms per call: 0.57 ms.
    
    SciPy function µs per call: 5264.94 µs.
    SciPy function ms per call: 5.26 ms.
    
    RustyLab is 9.27x quicker.
    
    RustyLab µs per call: 1.84 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.86 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 14.05x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.97 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 91.09x quicker.
    
    RustyLab µs per call: 0.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.55 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 103.56x quicker.
    
    RustyLab µs per call: 0.65 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.21 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 44.77x quicker.
    
    RustyLab µs per call: 0.64 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.72 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 43.06x quicker.
    
    RustyLab µs per call: 0.59 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.01 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 47.18x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.39 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 288.98x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.85 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 240.22x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.05 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 284.84x quicker.
    
    RustyLab µs per call: 0.90 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 59.56 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 66.51x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- BINOMIAL DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.binom.rvs(500, 0.5, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.rvs(500, 0.5, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PMF 
rustylab_time_per_call = timeit(lambda: rl.binom.pmf(3, 20, 0.1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.pmf(3, 20, 0.1), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF 
rustylab_time_per_call = timeit(lambda: rl.binom.cdf(3, 20, 0.1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.cdf(3, 20, 0.1), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF 
rustylab_time_per_call = timeit(lambda: rl.binom.sf(3, 20, 0.1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.sf(3, 20, 0.1), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF 
rustylab_time_per_call = timeit(lambda: rl.binom.ppf(0.8125, 5, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.ppf(0.8125, 5, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF 
rustylab_time_per_call = timeit(lambda: rl.binom.isf(0.8125, 5, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.isf(0.8125, 5, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN 
rustylab_time_per_call = timeit(lambda: rl.binom.median(20, 0.725), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.median(20, 0.725), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN 
rustylab_time_per_call = timeit(lambda: rl.binom.mean(20, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.mean(20, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE 
rustylab_time_per_call = timeit(lambda: rl.binom.var(20, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.var(20, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION 
rustylab_time_per_call = timeit(lambda: rl.binom.std(100, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.std(100, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CONFIDENCE INTERVAL
rustylab_time_per_call = timeit(lambda: rl.binom.interval(0.90, 20, 0.75), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.interval(0.90, 20, 0.75), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 700.50 µs.
    RustyLab ms per call: 0.70 ms.
    
    SciPy function µs per call: 3647.77 µs.
    SciPy function ms per call: 3.65 ms.
    
    RustyLab is 5.21x quicker.
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.81 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 117.25x quicker.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.51 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 76.22x quicker.
    
    RustyLab µs per call: 1.41 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.53 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 17.42x quicker.
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.98 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 84.00x quicker.
    
    RustyLab µs per call: 0.38 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.42 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 66.20x quicker.
    
    RustyLab µs per call: 4.04 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.44 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 6.55x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.00 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 150.36x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.02 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 170.86x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.92 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 192.93x quicker.
    
    RustyLab µs per call: 6.09 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 64.99 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 10.68x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- CAUCHY DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.cauchy.rvs(0, 1, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.rvs(0, 1, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PMF
rustylab_time_per_call = timeit(lambda: rl.cauchy.pdf(1.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.pdf(1.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.cauchy.cdf(1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.cdf(1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.cauchy.sf(1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.sf(1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.cauchy.ppf(0.75), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.ppf(0.75), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.cauchy.isf(0.75), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.isf(0.75), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.cauchy.median(0.0, 1.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.median(0.0, 1.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.cauchy.mean(0.0, 1.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.mean(0.0, 1.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.cauchy.var(0.0, 1.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.var(0.0, 1.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.cauchy.std(0.0, 1.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.std(0.0, 1.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# INTERVAL
rustylab_time_per_call = timeit(lambda: rl.cauchy.interval(0.95, 0.0, 1.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.cauchy.interval(0.95, 0.0, 1.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 298.22 µs.
    RustyLab ms per call: 0.30 ms.
    
    SciPy function µs per call: 2084.22 µs.
    SciPy function ms per call: 2.08 ms.
    
    RustyLab is 6.99x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.40 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 217.27x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.71 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 202.03x quicker.
    
    RustyLab µs per call: 0.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.39 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 126.30x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.62 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 362.06x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.44 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 321.49x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.02 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 343.98x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.67 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 196.79x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.45 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 204.01x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.39 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 197.26x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 55.46 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 425.83x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- CHI-SQUARED DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.chi2.rvs(2, 0, 1, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.rvs(2, 0, 1, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PDF
rustylab_time_per_call = timeit(lambda: rl.chi2.pdf(1, 2), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.pdf(1, 2), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.chi2.cdf(2, 2), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.cdf(2, 2), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.chi2.sf(2, 2), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.sf(2, 2), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.chi2.ppf(0.95, 4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.ppf(0.95, 4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.chi2.isf(0.95, 4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.isf(0.95, 4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.chi2.median(4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.median(4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.chi2.mean(4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.mean(4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.chi2.var(4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.var(4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.chi2.std(4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.std(4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# INTERVAL
rustylab_time_per_call = timeit(lambda: rl.chi2.interval(0.95, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.chi2.interval(0.95, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 206.77 µs.
    RustyLab ms per call: 0.21 ms.
    
    SciPy function µs per call: 891.27 µs.
    SciPy function ms per call: 0.89 ms.
    
    RustyLab is 4.31x quicker.
    
    RustyLab µs per call: 0.58 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.21 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 46.64x quicker.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.81 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 54.24x quicker.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.77 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 53.50x quicker.
    
    RustyLab µs per call: 1.00 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.01 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 26.90x quicker.
    
    RustyLab µs per call: 1.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.53 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 24.01x quicker.
    
    RustyLab µs per call: 1.00 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.81 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 26.84x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.03 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 206.32x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.81 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 201.70x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.31 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 222.29x quicker.
    
    RustyLab µs per call: 2.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.27 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 28.00x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- EXPONENTIAL DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.expon.rvs(0, 1, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.rvs(0, 1, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PDF
rustylab_time_per_call = timeit(lambda: rl.expon.pdf(7.5, 2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.pdf(7.5, 2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.expon.cdf(7.5, 2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.cdf(7.5, 2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.expon.sf(7.5, 2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.sf(7.5, 2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.expon.ppf(0.95, 2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.ppf(0.95, 2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.expon.isf(0.95, 2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.isf(0.95, 2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.expon.median(2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.median(2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.expon.mean(2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.mean(2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.expon.var(2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.var(2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.expon.std(2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.std(2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# INTERVAL
rustylab_time_per_call = timeit(lambda: rl.expon.interval(0.9, 2.5, 4.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expon.interval(0.9, 2.5, 4.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 132.00 µs.
    RustyLab ms per call: 0.13 ms.
    
    SciPy function µs per call: 885.24 µs.
    SciPy function ms per call: 0.89 ms.
    
    RustyLab is 6.71x quicker.
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.69 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 144.81x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.25 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 185.29x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.76 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 200.37x quicker.
    
    RustyLab µs per call: 0.40 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 31.35 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 77.47x quicker.
    
    RustyLab µs per call: 0.38 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.47 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 69.61x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.19 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 234.44x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.00 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 165.83x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.48 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 153.44x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.73 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 170.15x quicker.
    
    RustyLab µs per call: 0.65 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 59.44 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 91.58x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- F DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.f.rvs(5, 10, 0, 1, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.rvs(5, 10, 0, 1, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PDF
rustylab_time_per_call = timeit(lambda: rl.f.pdf(1.2, 5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.pdf(1.2, 5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.f.cdf(1.2, 5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.cdf(1.2, 5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.f.sf(1.2, 5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.sf(1.2, 5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.f.ppf(0.95, 5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.ppf(0.95, 5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.f.isf(0.95, 5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.isf(0.95, 5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.f.median(5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.median(5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.f.mean(5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.mean(5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.f.var(5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.var(5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.f.std(5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.std(5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# INTERVAL
rustylab_time_per_call = timeit(lambda: rl.f.interval(0.95, 5, 10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.f.interval(0.95, 5, 10), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 578.33 µs.
    RustyLab ms per call: 0.58 ms.
    
    SciPy function µs per call: 5239.41 µs.
    SciPy function ms per call: 5.24 ms.
    
    RustyLab is 9.06x quicker.
    
    RustyLab µs per call: 1.97 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 36.81 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 18.73x quicker.
    
    RustyLab µs per call: 0.51 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.83 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 46.99x quicker.
    
    RustyLab µs per call: 0.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.71 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 49.34x quicker.
    
    RustyLab µs per call: 1.54 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.13 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 20.79x quicker.
    
    RustyLab µs per call: 1.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.48 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 26.67x quicker.
    
    RustyLab µs per call: 1.51 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 31.32 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 20.70x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 74.59 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 750.48x quicker.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 72.03 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 475.80x quicker.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 73.31 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 289.68x quicker.
    
    RustyLab µs per call: 3.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 59.57 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 19.46x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- GAMMA DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.gamma.rvs(3, 5, 1, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.rvs(3, 5, 1, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PDF
rustylab_time_per_call = timeit(lambda: rl.gamma.pdf(3, 4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.pdf(3, 4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.gamma.cdf(3, 4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.cdf(3, 4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.gamma.sf(3, 4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.sf(3, 4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.gamma.ppf(0.5, 2), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.ppf(0.5, 2), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.gamma.isf(0.5, 2), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.isf(0.5, 2), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.gamma.median(4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.median(4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.gamma.mean(4), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.mean(4), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.gamma.var(3.0, 1.0, 2.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.var(3.0, 1.0, 2.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.gamma.std(3.0, 1.0, 2.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.std(3.0, 1.0, 2.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# INTERVAL
rustylab_time_per_call = timeit(lambda: rl.gamma.interval(0.99, 10.0, 2.0, 1.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma.interval(0.99, 10.0, 2.0, 1.0), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 242.30 µs.
    RustyLab ms per call: 0.24 ms.
    
    SciPy function µs per call: 2474.37 µs.
    SciPy function ms per call: 2.47 ms.
    
    RustyLab is 10.21x quicker.
    
    RustyLab µs per call: 0.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.43 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 50.76x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.66 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 65.31x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.76 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 85.59x quicker.
    
    RustyLab µs per call: 0.96 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 35.22 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 36.62x quicker.
    
    RustyLab µs per call: 0.96 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.50 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 26.51x quicker.
    
    RustyLab µs per call: 0.98 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.23 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 25.86x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.64 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 196.87x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.07 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 197.57x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.44 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 179.80x quicker.
    
    RustyLab µs per call: 2.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 51.44 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 23.89x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- NORMAL DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.norm.rvs(0, 1, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.rvs(0, 1, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PMF
rustylab_time_per_call = timeit(lambda: rl.norm.pdf(1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.pdf(1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.norm.cdf(1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.cdf(1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.norm.sf(1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.sf(1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.norm.ppf(0.8413447460685429), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.ppf(0.8413447460685429), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.norm.isf(0.8413447460685429), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.isf(0.8413447460685429), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.norm.median(2.0, 0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.median(2.0, 0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.norm.mean(2.0, 0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.mean(2.0, 0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.norm.var(2.0, 0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.var(2.0, 0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.norm.std(2.0, 0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.std(2.0, 0.5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# INTERVAL
rustylab_time_per_call = timeit(lambda: rl.norm.interval(0.99, 5.0, 2.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.interval(0.99, 5.0, 2.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 176.54 µs.
    RustyLab ms per call: 0.18 ms.
    
    SciPy function µs per call: 1260.82 µs.
    SciPy function ms per call: 1.26 ms.
    
    RustyLab is 7.14x quicker.
    
    RustyLab µs per call: 0.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.69 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 143.38x quicker.
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.48 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 96.05x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.91 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 92.33x quicker.
    
    RustyLab µs per call: 0.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.43 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 103.51x quicker.
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.37 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 158.71x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.52 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 297.20x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.40 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 205.40x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.21 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 170.62x quicker.
    
    RustyLab µs per call: 0.18 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 116.85x quicker.
    
    RustyLab µs per call: 0.67 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 55.68 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 82.87x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- POISSON DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.poisson.rvs(10, size = 100000), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.rvs(10, size = 100000), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PMF
rustylab_time_per_call = timeit(lambda: rl.poisson.pmf(5, 4, 1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.pmf(5, 4, 1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.poisson.cdf(2, 1, 1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.cdf(2, 1, 1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.poisson.sf(2, 1, 1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.sf(2, 1, 1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.poisson.ppf(0.5, 1, 2), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.ppf(0.5, 1, 2), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.poisson.isf(0.5, 1, 2), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.isf(0.5, 1, 2), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.poisson.median(2), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.median(2), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.poisson.mean(2.5, 3), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.mean(2.5, 3), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.poisson.var(2.5, 3), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.var(2.5, 3), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.poisson.std(2.5, 3), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.std(2.5, 3), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CONFIDENCE INTERVAL
rustylab_time_per_call = timeit(lambda: rl.poisson.interval(0.99, 2.0, 1), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.interval(0.99, 2.0, 1), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 653.86 µs.
    RustyLab ms per call: 0.65 ms.
    
    SciPy function µs per call: 4850.54 µs.
    SciPy function ms per call: 4.85 ms.
    
    RustyLab is 7.42x quicker.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.38 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 148.22x quicker.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.86 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 59.76x quicker.
    
    RustyLab µs per call: 0.45 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.41 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 58.23x quicker.
    
    RustyLab µs per call: 1.73 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.48 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.29x quicker.
    
    RustyLab µs per call: 1.75 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.42 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.08x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.50 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 322.21x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.73 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 437.18x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.91 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 439.56x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.90 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 467.31x quicker.
    
    RustyLab µs per call: 2.85 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.41 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 20.51x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- RANDINT DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.randint.rvs(10, 20, 5, size = 100000), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.rvs(10, 21, 5, size = 100000), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PMF
rustylab_time_per_call = timeit(lambda: rl.randint.pmf(3, 1, 5, 0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.pmf(3, 1, 6, 0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.randint.cdf(2, 0, 4), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.cdf(2, 0, 5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.randint.sf(1, 0, 4), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.sf(1, 0, 5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.randint.ppf(0.9, 1, 6, loc=10), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.ppf(0.9, 1, 7, loc=10), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.randint.isf(0.9, 1, 6, loc=10), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.isf(0.9, 1, 7, loc=10), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.randint.median(10, 20, loc=5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.median(10, 21, loc=5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.randint.mean(2, 4, loc = 10), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.mean(2, 5, loc = 10), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.randint.var(2, 4), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.var(2, 5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.randint.std(2, 4), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.std(2, 5), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CONFIDENCE INTERVAL
rustylab_time_per_call = timeit(lambda: rl.randint.interval(0.90, 2, 6), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.interval(0.90, 2, 7), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

```

    Number of runs: 100.
    
    RustyLab µs per call: 106.76 µs.
    RustyLab ms per call: 0.11 ms.
    
    SciPy function µs per call: 765.05 µs.
    SciPy function ms per call: 0.77 ms.
    
    RustyLab is 7.17x quicker.
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.61 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 159.48x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.76 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 243.94x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.18 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 223.07x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.17 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 250.81x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.79 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 283.37x quicker.
    
    RustyLab µs per call: 0.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 42.15 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 138.06x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.38 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 216.35x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.43 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 342.23x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.33 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 234.32x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 86.77 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 381.85x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- STUDENT'S T-DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.t.rvs(5, 2, 1, size = 100000), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.rvs(5, 2, 1, size = 100000), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PDF
rustylab_time_per_call = timeit(lambda: rl.t.pdf(-1.2345, 6789), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.pdf(-1.2345, 6789), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.t.cdf(-1.2345, 6789), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.cdf(-1.2345, 6789), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.t.sf(-1.2345, 6789), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.sf(-1.2345, 6789), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.t.ppf(0.3331577611027119, 7.0, 5.0, 10.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.ppf(0.3331577611027119, 7.0, 5.0, 10.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.t.isf(0.3331577611027119, 7.0, 5.0, 10.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.isf(0.3331577611027119, 7.0, 5.0, 10.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.t.median(10.0, 2.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.median(10.0, 2.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.t.mean(10.0, 2.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.mean(10.0, 2.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.t.var(10.0, 2.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.var(10.0, 2.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.t.std(10.0, 2.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.std(10.0, 2.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CONFIDENCE INTERVAL
rustylab_time_per_call = timeit(lambda: rl.t.interval(0.99, 5.0, 5.0, 2.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.t.interval(0.99, 5.0, 5.0, 2.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 271.04 µs.
    RustyLab ms per call: 0.27 ms.
    
    SciPy function µs per call: 3895.39 µs.
    SciPy function ms per call: 3.90 ms.
    
    RustyLab is 14.37x quicker.
    
    RustyLab µs per call: 1.27 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 61.57 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 48.29x quicker.
    
    RustyLab µs per call: 0.69 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.42 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 48.53x quicker.
    
    RustyLab µs per call: 0.59 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.19 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 37.87x quicker.
    
    RustyLab µs per call: 1.52 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.84 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 16.99x quicker.
    
    RustyLab µs per call: 1.49 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.16 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 16.20x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.00 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 238.10x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 84.38 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 824.92x quicker.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 79.87 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 531.46x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 97.53 µs.
    SciPy function ms per call: 0.10 ms.
    
    RustyLab is 785.04x quicker.
    
    RustyLab µs per call: 10.23 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 54.62 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 5.34x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- UNIFORM DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.uniform.rvs(0, 1, size = 100000), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.rvs(0, 1, size = 100000), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PDF
rustylab_time_per_call = timeit(lambda: rl.uniform.pdf(2.5, 5.5, 4), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.pdf(2.5, 5.5, 4), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CDF
rustylab_time_per_call = timeit(lambda: rl.uniform.cdf(2, 0, 3), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.cdf(2, 0, 3), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# SF
rustylab_time_per_call = timeit(lambda: rl.uniform.sf(2, 0, 3), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.sf(2, 0, 3), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# PPF
rustylab_time_per_call = timeit(lambda: rl.uniform.ppf(0.75, 2.5, 4.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.ppf(0.75, 2.5, 4.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# ISF
rustylab_time_per_call = timeit(lambda: rl.uniform.isf(0.75, 2.5, 4.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.isf(0.75, 2.5, 4.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEDIAN
rustylab_time_per_call = timeit(lambda: rl.uniform.median(0.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.median(0.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# MEAN
rustylab_time_per_call = timeit(lambda: rl.uniform.mean(0.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.mean(0.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# VARIANCE
rustylab_time_per_call = timeit(lambda: rl.uniform.var(0.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.var(0.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# STANDARD DEVIATION
rustylab_time_per_call = timeit(lambda: rl.uniform.std(0.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.std(0.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

# CONFIDENCE INTERVAL
rustylab_time_per_call = timeit(lambda: rl.uniform.interval(0.99, 0.0, 3.0), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.uniform.interval(0.99, 0.0, 3.0), number=RUNS) / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

```

    Number of runs: 100.
    
    RustyLab µs per call: 130.79 µs.
    RustyLab ms per call: 0.13 ms.
    
    SciPy function µs per call: 453.93 µs.
    SciPy function ms per call: 0.45 ms.
    
    RustyLab is 3.47x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.20 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 72.44x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.48 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 169.54x quicker.
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.03 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 103.39x quicker.
    
    RustyLab µs per call: 0.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.68 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 142.25x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.94 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 222.86x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.24 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 289.67x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.90 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 148.74x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.26 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 133.36x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.85 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 145.09x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 55.06 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 380.82x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- ALL DISTRIBUTIONS - PL.SERIES - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
n = 1_000_000
rng = np.random.default_rng(0)
data = pl.DataFrame({
    "u": rng.uniform(0.01, 0.99, n),     # scaled below into each continuous support
    "q": rng.uniform(0.001, 0.999, n),   # probabilities, for ppf and isf
    "k": rng.integers(0, 20, n),         # counts, for the discrete distributions
})

# distribution: (RustyLab parameters, SciPy parameters, column for pdf/pmf/cdf/sf)
# SciPy's randint excludes `high`, RustyLab's includes it.
DISTRIBUTIONS = {
    "bernoulli": ((0.3,),      (0.3,),      pl.col("k")),
    "beta":      ((2.0, 5.0),  (2.0, 5.0),  pl.col("u")),
    "binom":     ((20, 0.4),   (20, 0.4),   pl.col("k")),
    "cauchy":    ((),          (),          pl.col("u") * 10.0 - 5.0),
    "chi2":      ((4.0,),      (4.0,),      pl.col("u") * 10.0),
    "expon":     ((),          (),          pl.col("u") * 5.0),
    "f":         ((5.0, 10.0), (5.0, 10.0), pl.col("u") * 5.0),
    "gamma":     ((2.5,),      (2.5,),      pl.col("u") * 10.0),
    "norm":      ((),          (),          pl.col("u") * 6.0 - 3.0),
    "poisson":   ((4.0,),      (4.0,),      pl.col("k")),
    "randint":   ((0, 19),     (0, 20),     pl.col("k")),
    "t":         ((5.0,),      (5.0,),      pl.col("u") * 6.0 - 3.0),
    "uniform":   ((),          (),          pl.col("u")),
}
DISCRETE = {"bernoulli", "binom", "poisson", "randint"}

RUNS = 10
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for dist, (rl_params, sc_params, column) in DISTRIBUTIONS.items():
    rl_dist, sc_dist = getattr(rl, dist), getattr(sc, dist)
    frame = data.with_columns(column.alias("x"))
    density = "pmf" if dist in DISCRETE else "pdf"

    for method, argument in ((density, "x"), ("cdf", "x"), ("sf", "x"), ("ppf", "q"), ("isf", "q")):
        rl_func, sc_func = getattr(rl_dist, method), getattr(sc_dist, method)

        # Hoisted out of the timing: converting the column would otherwise dominate it.
        series = frame[argument]
        values = series.to_numpy()

        # Doubles as a correctness check, and warms both functions before the first run.
        assert np.allclose(rl_func(series, *rl_params).to_numpy(), sc_func(values, *sc_params), rtol = 1e-8, atol = 1e-300, equal_nan = True), (dist, method)

        rustylab_time_per_call = timeit(lambda: rl_func(series, *rl_params), number = RUNS) / RUNS
        alt_func_time_per_call = timeit(lambda: sc_func(values, *sc_params), number = RUNS) / RUNS

        print(f"---- {dist.upper()} {method.upper()} ----")

        print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
        print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

        print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
        print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

        ratio = alt_func_time_per_call / rustylab_time_per_call
        benchmark_results.append(ratio)
        print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 10. Rows per call: 1,000,000.
    ---- BERNOULLI PMF ----
    
    RustyLab µs per call: 842.86 µs.
    RustyLab ms per call: 0.84 ms.
    
    SciPy function µs per call: 11914.70 µs.
    SciPy function ms per call: 11.91 ms.
    
    RustyLab is 14.14x quicker.
    
    ---- BERNOULLI CDF ----
    
    RustyLab µs per call: 701.48 µs.
    RustyLab ms per call: 0.70 ms.
    
    SciPy function µs per call: 10688.97 µs.
    SciPy function ms per call: 10.69 ms.
    
    RustyLab is 15.24x quicker.
    
    ---- BERNOULLI SF ----
    
    RustyLab µs per call: 654.94 µs.
    RustyLab ms per call: 0.65 ms.
    
    SciPy function µs per call: 8781.45 µs.
    SciPy function ms per call: 8.78 ms.
    
    RustyLab is 13.41x quicker.
    
    ---- BERNOULLI PPF ----
    
    RustyLab µs per call: 1663.76 µs.
    RustyLab ms per call: 1.66 ms.
    
    SciPy function µs per call: 65012.27 µs.
    SciPy function ms per call: 65.01 ms.
    
    RustyLab is 39.08x quicker.
    
    ---- BERNOULLI ISF ----
    
    RustyLab µs per call: 922.64 µs.
    RustyLab ms per call: 0.92 ms.
    
    SciPy function µs per call: 62574.09 µs.
    SciPy function ms per call: 62.57 ms.
    
    RustyLab is 67.82x quicker.
    
    ---- BETA PDF ----
    
    RustyLab µs per call: 138325.35 µs.
    RustyLab ms per call: 138.33 ms.
    
    SciPy function µs per call: 68620.81 µs.
    SciPy function ms per call: 68.62 ms.
    
    RustyLab is 0.50x slower.
    
    ---- BETA CDF ----
    
    RustyLab µs per call: 38874.79 µs.
    RustyLab ms per call: 38.87 ms.
    
    SciPy function µs per call: 41266.85 µs.
    SciPy function ms per call: 41.27 ms.
    
    RustyLab is 1.06x quicker.
    
    ---- BETA SF ----
    
    RustyLab µs per call: 37777.08 µs.
    RustyLab ms per call: 37.78 ms.
    
    SciPy function µs per call: 549845.67 µs.
    SciPy function ms per call: 549.85 ms.
    
    RustyLab is 14.56x quicker.
    
    ---- BETA PPF ----
    
    RustyLab µs per call: 60221.35 µs.
    RustyLab ms per call: 60.22 ms.
    
    SciPy function µs per call: 532247.05 µs.
    SciPy function ms per call: 532.25 ms.
    
    RustyLab is 8.84x quicker.
    
    ---- BETA ISF ----
    
    RustyLab µs per call: 61490.74 µs.
    RustyLab ms per call: 61.49 ms.
    
    SciPy function µs per call: 530663.43 µs.
    SciPy function ms per call: 530.66 ms.
    
    RustyLab is 8.63x quicker.
    
    ---- BINOM PMF ----
    
    RustyLab µs per call: 7284.80 µs.
    RustyLab ms per call: 7.28 ms.
    
    SciPy function µs per call: 78290.89 µs.
    SciPy function ms per call: 78.29 ms.
    
    RustyLab is 10.75x quicker.
    
    ---- BINOM CDF ----
    
    RustyLab µs per call: 67635.10 µs.
    RustyLab ms per call: 67.64 ms.
    
    SciPy function µs per call: 53037.72 µs.
    SciPy function ms per call: 53.04 ms.
    
    RustyLab is 0.78x slower.
    
    ---- BINOM SF ----
    
    RustyLab µs per call: 76462.48 µs.
    RustyLab ms per call: 76.46 ms.
    
    SciPy function µs per call: 52875.58 µs.
    SciPy function ms per call: 52.88 ms.
    
    RustyLab is 0.69x slower.
    
    ---- BINOM PPF ----
    
    RustyLab µs per call: 238206.30 µs.
    RustyLab ms per call: 238.21 ms.
    
    SciPy function µs per call: 281539.10 µs.
    SciPy function ms per call: 281.54 ms.
    
    RustyLab is 1.18x quicker.
    
    ---- BINOM ISF ----
    
    RustyLab µs per call: 371749.95 µs.
    RustyLab ms per call: 371.75 ms.
    
    SciPy function µs per call: 281847.69 µs.
    SciPy function ms per call: 281.85 ms.
    
    RustyLab is 0.76x slower.
    
    ---- CAUCHY PDF ----
    
    RustyLab µs per call: 1006.24 µs.
    RustyLab ms per call: 1.01 ms.
    
    SciPy function µs per call: 13468.30 µs.
    SciPy function ms per call: 13.47 ms.
    
    RustyLab is 13.38x quicker.
    
    ---- CAUCHY CDF ----
    
    RustyLab µs per call: 2308.35 µs.
    RustyLab ms per call: 2.31 ms.
    
    SciPy function µs per call: 16848.23 µs.
    SciPy function ms per call: 16.85 ms.
    
    RustyLab is 7.30x quicker.
    
    ---- CAUCHY SF ----
    
    RustyLab µs per call: 2168.02 µs.
    RustyLab ms per call: 2.17 ms.
    
    SciPy function µs per call: 15450.00 µs.
    SciPy function ms per call: 15.45 ms.
    
    RustyLab is 7.13x quicker.
    
    ---- CAUCHY PPF ----
    
    RustyLab µs per call: 1973.06 µs.
    RustyLab ms per call: 1.97 ms.
    
    SciPy function µs per call: 31245.80 µs.
    SciPy function ms per call: 31.25 ms.
    
    RustyLab is 15.84x quicker.
    
    ---- CAUCHY ISF ----
    
    RustyLab µs per call: 2518.29 µs.
    RustyLab ms per call: 2.52 ms.
    
    SciPy function µs per call: 33597.08 µs.
    SciPy function ms per call: 33.60 ms.
    
    RustyLab is 13.34x quicker.
    
    ---- CHI2 PDF ----
    
    RustyLab µs per call: 25878.78 µs.
    RustyLab ms per call: 25.88 ms.
    
    SciPy function µs per call: 24810.85 µs.
    SciPy function ms per call: 24.81 ms.
    
    RustyLab is 0.96x slower.
    
    ---- CHI2 CDF ----
    
    RustyLab µs per call: 20463.05 µs.
    RustyLab ms per call: 20.46 ms.
    
    SciPy function µs per call: 53143.07 µs.
    SciPy function ms per call: 53.14 ms.
    
    RustyLab is 2.60x quicker.
    
    ---- CHI2 SF ----
    
    RustyLab µs per call: 20592.53 µs.
    RustyLab ms per call: 20.59 ms.
    
    SciPy function µs per call: 52018.79 µs.
    SciPy function ms per call: 52.02 ms.
    
    RustyLab is 2.53x quicker.
    
    ---- CHI2 PPF ----
    
    RustyLab µs per call: 77920.50 µs.
    RustyLab ms per call: 77.92 ms.
    
    SciPy function µs per call: 271556.44 µs.
    SciPy function ms per call: 271.56 ms.
    
    RustyLab is 3.49x quicker.
    
    ---- CHI2 ISF ----
    
    RustyLab µs per call: 78633.07 µs.
    RustyLab ms per call: 78.63 ms.
    
    SciPy function µs per call: 266475.81 µs.
    SciPy function ms per call: 266.48 ms.
    
    RustyLab is 3.39x quicker.
    
    ---- EXPON PDF ----
    
    RustyLab µs per call: 1259.04 µs.
    RustyLab ms per call: 1.26 ms.
    
    SciPy function µs per call: 13839.10 µs.
    SciPy function ms per call: 13.84 ms.
    
    RustyLab is 10.99x quicker.
    
    ---- EXPON CDF ----
    
    RustyLab µs per call: 1753.27 µs.
    RustyLab ms per call: 1.75 ms.
    
    SciPy function µs per call: 18790.66 µs.
    SciPy function ms per call: 18.79 ms.
    
    RustyLab is 10.72x quicker.
    
    ---- EXPON SF ----
    
    RustyLab µs per call: 1086.40 µs.
    RustyLab ms per call: 1.09 ms.
    
    SciPy function µs per call: 13718.10 µs.
    SciPy function ms per call: 13.72 ms.
    
    RustyLab is 12.63x quicker.
    
    ---- EXPON PPF ----
    
    RustyLab µs per call: 21476.04 µs.
    RustyLab ms per call: 21.48 ms.
    
    SciPy function µs per call: 22531.77 µs.
    SciPy function ms per call: 22.53 ms.
    
    RustyLab is 1.05x quicker.
    
    ---- EXPON ISF ----
    
    RustyLab µs per call: 22072.07 µs.
    RustyLab ms per call: 22.07 ms.
    
    SciPy function µs per call: 16099.24 µs.
    SciPy function ms per call: 16.10 ms.
    
    RustyLab is 0.73x slower.
    
    ---- F PDF ----
    
    RustyLab µs per call: 155142.67 µs.
    RustyLab ms per call: 155.14 ms.
    
    SciPy function µs per call: 61987.97 µs.
    SciPy function ms per call: 61.99 ms.
    
    RustyLab is 0.40x slower.
    
    ---- F CDF ----
    
    RustyLab µs per call: 33054.14 µs.
    RustyLab ms per call: 33.05 ms.
    
    SciPy function µs per call: 265837.99 µs.
    SciPy function ms per call: 265.84 ms.
    
    RustyLab is 8.04x quicker.
    
    ---- F SF ----
    
    RustyLab µs per call: 34001.48 µs.
    RustyLab ms per call: 34.00 ms.
    
    SciPy function µs per call: 266303.60 µs.
    SciPy function ms per call: 266.30 ms.
    
    RustyLab is 7.83x quicker.
    
    ---- F PPF ----
    
    RustyLab µs per call: 158862.96 µs.
    RustyLab ms per call: 158.86 ms.
    
    SciPy function µs per call: 927039.02 µs.
    SciPy function ms per call: 927.04 ms.
    
    RustyLab is 5.84x quicker.
    
    ---- F ISF ----
    
    RustyLab µs per call: 159493.68 µs.
    RustyLab ms per call: 159.49 ms.
    
    SciPy function µs per call: 930992.36 µs.
    SciPy function ms per call: 930.99 ms.
    
    RustyLab is 5.84x quicker.
    
    ---- GAMMA PDF ----
    
    RustyLab µs per call: 26019.20 µs.
    RustyLab ms per call: 26.02 ms.
    
    SciPy function µs per call: 23336.51 µs.
    SciPy function ms per call: 23.34 ms.
    
    RustyLab is 0.90x slower.
    
    ---- GAMMA CDF ----
    
    RustyLab µs per call: 28955.05 µs.
    RustyLab ms per call: 28.96 ms.
    
    SciPy function µs per call: 91010.77 µs.
    SciPy function ms per call: 91.01 ms.
    
    RustyLab is 3.14x quicker.
    
    ---- GAMMA SF ----
    
    RustyLab µs per call: 25661.31 µs.
    RustyLab ms per call: 25.66 ms.
    
    SciPy function µs per call: 87488.66 µs.
    SciPy function ms per call: 87.49 ms.
    
    RustyLab is 3.41x quicker.
    
    ---- GAMMA PPF ----
    
    RustyLab µs per call: 86906.85 µs.
    RustyLab ms per call: 86.91 ms.
    
    SciPy function µs per call: 346851.07 µs.
    SciPy function ms per call: 346.85 ms.
    
    RustyLab is 3.99x quicker.
    
    ---- GAMMA ISF ----
    
    RustyLab µs per call: 88087.78 µs.
    RustyLab ms per call: 88.09 ms.
    
    SciPy function µs per call: 349739.48 µs.
    SciPy function ms per call: 349.74 ms.
    
    RustyLab is 3.97x quicker.
    
    ---- NORM PDF ----
    
    RustyLab µs per call: 1688.80 µs.
    RustyLab ms per call: 1.69 ms.
    
    SciPy function µs per call: 14270.92 µs.
    SciPy function ms per call: 14.27 ms.
    
    RustyLab is 8.45x quicker.
    
    ---- NORM CDF ----
    
    RustyLab µs per call: 9850.66 µs.
    RustyLab ms per call: 9.85 ms.
    
    SciPy function µs per call: 25471.88 µs.
    SciPy function ms per call: 25.47 ms.
    
    RustyLab is 2.59x quicker.
    
    ---- NORM SF ----
    
    RustyLab µs per call: 10230.02 µs.
    RustyLab ms per call: 10.23 ms.
    
    SciPy function µs per call: 27683.79 µs.
    SciPy function ms per call: 27.68 ms.
    
    RustyLab is 2.71x quicker.
    
    ---- NORM PPF ----
    
    RustyLab µs per call: 8679.09 µs.
    RustyLab ms per call: 8.68 ms.
    
    SciPy function µs per call: 27406.04 µs.
    SciPy function ms per call: 27.41 ms.
    
    RustyLab is 3.16x quicker.
    
    ---- NORM ISF ----
    
    RustyLab µs per call: 9033.32 µs.
    RustyLab ms per call: 9.03 ms.
    
    SciPy function µs per call: 26217.73 µs.
    SciPy function ms per call: 26.22 ms.
    
    RustyLab is 2.90x quicker.
    
    ---- POISSON PMF ----
    
    RustyLab µs per call: 2483.20 µs.
    RustyLab ms per call: 2.48 ms.
    
    SciPy function µs per call: 36618.11 µs.
    SciPy function ms per call: 36.62 ms.
    
    RustyLab is 14.75x quicker.
    
    ---- POISSON CDF ----
    
    RustyLab µs per call: 57144.82 µs.
    RustyLab ms per call: 57.14 ms.
    
    SciPy function µs per call: 64945.43 µs.
    SciPy function ms per call: 64.95 ms.
    
    RustyLab is 1.14x quicker.
    
    ---- POISSON SF ----
    
    RustyLab µs per call: 56279.40 µs.
    RustyLab ms per call: 56.28 ms.
    
    SciPy function µs per call: 65192.53 µs.
    SciPy function ms per call: 65.19 ms.
    
    RustyLab is 1.16x quicker.
    
    ---- POISSON PPF ----
    
    RustyLab µs per call: 163395.38 µs.
    RustyLab ms per call: 163.40 ms.
    
    SciPy function µs per call: 1364864.23 µs.
    SciPy function ms per call: 1364.86 ms.
    
    RustyLab is 8.35x quicker.
    
    ---- POISSON ISF ----
    
    RustyLab µs per call: 164102.65 µs.
    RustyLab ms per call: 164.10 ms.
    
    SciPy function µs per call: 1366363.39 µs.
    SciPy function ms per call: 1366.36 ms.
    
    RustyLab is 8.33x quicker.
    
    ---- RANDINT PMF ----
    
    RustyLab µs per call: 773.50 µs.
    RustyLab ms per call: 0.77 ms.
    
    SciPy function µs per call: 17746.13 µs.
    SciPy function ms per call: 17.75 ms.
    
    RustyLab is 22.94x quicker.
    
    ---- RANDINT CDF ----
    
    RustyLab µs per call: 657.57 µs.
    RustyLab ms per call: 0.66 ms.
    
    SciPy function µs per call: 15475.57 µs.
    SciPy function ms per call: 15.48 ms.
    
    RustyLab is 23.53x quicker.
    
    ---- RANDINT SF ----
    
    RustyLab µs per call: 915.12 µs.
    RustyLab ms per call: 0.92 ms.
    
    SciPy function µs per call: 14692.09 µs.
    SciPy function ms per call: 14.69 ms.
    
    RustyLab is 16.05x quicker.
    
    ---- RANDINT PPF ----
    
    RustyLab µs per call: 2125.53 µs.
    RustyLab ms per call: 2.13 ms.
    
    SciPy function µs per call: 25296.80 µs.
    SciPy function ms per call: 25.30 ms.
    
    RustyLab is 11.90x quicker.
    
    ---- RANDINT ISF ----
    
    RustyLab µs per call: 2273.85 µs.
    RustyLab ms per call: 2.27 ms.
    
    SciPy function µs per call: 26165.29 µs.
    SciPy function ms per call: 26.17 ms.
    
    RustyLab is 11.51x quicker.
    
    ---- T PDF ----
    
    RustyLab µs per call: 149325.43 µs.
    RustyLab ms per call: 149.33 ms.
    
    SciPy function µs per call: 48880.30 µs.
    SciPy function ms per call: 48.88 ms.
    
    RustyLab is 0.33x slower.
    
    ---- T CDF ----
    
    RustyLab µs per call: 26527.94 µs.
    RustyLab ms per call: 26.53 ms.
    
    SciPy function µs per call: 183687.14 µs.
    SciPy function ms per call: 183.69 ms.
    
    RustyLab is 6.92x quicker.
    
    ---- T SF ----
    
    RustyLab µs per call: 27671.43 µs.
    RustyLab ms per call: 27.67 ms.
    
    SciPy function µs per call: 186266.94 µs.
    SciPy function ms per call: 186.27 ms.
    
    RustyLab is 6.73x quicker.
    
    ---- T PPF ----
    
    RustyLab µs per call: 331694.88 µs.
    RustyLab ms per call: 331.69 ms.
    
    SciPy function µs per call: 262493.54 µs.
    SciPy function ms per call: 262.49 ms.
    
    RustyLab is 0.79x slower.
    
    ---- T ISF ----
    
    RustyLab µs per call: 329593.28 µs.
    RustyLab ms per call: 329.59 ms.
    
    SciPy function µs per call: 263538.36 µs.
    SciPy function ms per call: 263.54 ms.
    
    RustyLab is 0.80x slower.
    
    ---- UNIFORM PDF ----
    
    RustyLab µs per call: 790.95 µs.
    RustyLab ms per call: 0.79 ms.
    
    SciPy function µs per call: 11894.00 µs.
    SciPy function ms per call: 11.89 ms.
    
    RustyLab is 15.04x quicker.
    
    ---- UNIFORM CDF ----
    
    RustyLab µs per call: 815.68 µs.
    RustyLab ms per call: 0.82 ms.
    
    SciPy function µs per call: 12069.60 µs.
    SciPy function ms per call: 12.07 ms.
    
    RustyLab is 14.80x quicker.
    
    ---- UNIFORM SF ----
    
    RustyLab µs per call: 937.89 µs.
    RustyLab ms per call: 0.94 ms.
    
    SciPy function µs per call: 12506.49 µs.
    SciPy function ms per call: 12.51 ms.
    
    RustyLab is 13.33x quicker.
    
    ---- UNIFORM PPF ----
    
    RustyLab µs per call: 975.59 µs.
    RustyLab ms per call: 0.98 ms.
    
    SciPy function µs per call: 15759.71 µs.
    SciPy function ms per call: 15.76 ms.
    
    RustyLab is 16.15x quicker.
    
    ---- UNIFORM ISF ----
    
    RustyLab µs per call: 1144.07 µs.
    RustyLab ms per call: 1.14 ms.
    
    SciPy function µs per call: 16306.52 µs.
    SciPy function ms per call: 16.31 ms.
    
    RustyLab is 14.25x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- ALL DISTRIBUTIONS - EXPRESSION - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
# `rustylab.expr.stats` against what a Polars user writes to call SciPy from a query:
# `map_batches`, which hands the column over as one NumPy array.
RUNS = 10
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for dist, (rl_params, sc_params, column) in DISTRIBUTIONS.items():
    expr_dist, sc_dist = getattr(expr.stats, dist), getattr(sc, dist)
    frame = data.with_columns(column.alias("x"))
    density = "pmf" if dist in DISCRETE else "pdf"

    for method, argument in ((density, "x"), ("cdf", "x"), ("sf", "x"), ("ppf", "q"), ("isf", "q")):
        expr_func, sc_func = getattr(expr_dist, method), getattr(sc_dist, method)
        rustylab_query = lambda: frame.select(expr_func(argument, *rl_params).cast(pl.Float64).alias("out"))
        scipy_query = lambda: frame.select(
            pl.col(argument).map_batches(lambda s: pl.Series(sc_func(s.to_numpy(), *sc_params)), return_dtype = pl.Float64).alias("out")
        )

        # Doubles as a correctness check, and warms both queries before the first run.
        assert np.allclose(rustylab_query()["out"].to_numpy(), scipy_query()["out"].to_numpy(), rtol = 1e-8, atol = 1e-300, equal_nan = True), (dist, method)

        rustylab_time_per_call = timeit(rustylab_query, number = RUNS) / RUNS
        alt_func_time_per_call = timeit(scipy_query, number = RUNS) / RUNS

        print(f"---- {dist.upper()} {method.upper()} ----")

        print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
        print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

        print(f"\nSciPy (map_batches) µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
        print(f"SciPy (map_batches) ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

        ratio = alt_func_time_per_call / rustylab_time_per_call
        benchmark_results.append(ratio)
        print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 10. Rows per call: 1,000,000.
    ---- BERNOULLI PMF ----
    
    RustyLab µs per call: 1141.39 µs.
    RustyLab ms per call: 1.14 ms.
    
    SciPy (map_batches) µs per call: 11605.38 µs.
    SciPy (map_batches) ms per call: 11.61 ms.
    
    RustyLab is 10.17x quicker.
    
    ---- BERNOULLI CDF ----
    
    RustyLab µs per call: 1165.88 µs.
    RustyLab ms per call: 1.17 ms.
    
    SciPy (map_batches) µs per call: 10273.97 µs.
    SciPy (map_batches) ms per call: 10.27 ms.
    
    RustyLab is 8.81x quicker.
    
    ---- BERNOULLI SF ----
    
    RustyLab µs per call: 902.92 µs.
    RustyLab ms per call: 0.90 ms.
    
    SciPy (map_batches) µs per call: 6913.73 µs.
    SciPy (map_batches) ms per call: 6.91 ms.
    
    RustyLab is 7.66x quicker.
    
    ---- BERNOULLI PPF ----
    
    RustyLab µs per call: 2094.56 µs.
    RustyLab ms per call: 2.09 ms.
    
    SciPy (map_batches) µs per call: 62691.24 µs.
    SciPy (map_batches) ms per call: 62.69 ms.
    
    RustyLab is 29.93x quicker.
    
    ---- BERNOULLI ISF ----
    
    RustyLab µs per call: 1674.49 µs.
    RustyLab ms per call: 1.67 ms.
    
    SciPy (map_batches) µs per call: 60756.38 µs.
    SciPy (map_batches) ms per call: 60.76 ms.
    
    RustyLab is 36.28x quicker.
    
    ---- BETA PDF ----
    
    RustyLab µs per call: 141947.61 µs.
    RustyLab ms per call: 141.95 ms.
    
    SciPy (map_batches) µs per call: 65933.94 µs.
    SciPy (map_batches) ms per call: 65.93 ms.
    
    RustyLab is 0.46x slower.
    
    ---- BETA CDF ----
    
    RustyLab µs per call: 38758.25 µs.
    RustyLab ms per call: 38.76 ms.
    
    SciPy (map_batches) µs per call: 37070.99 µs.
    SciPy (map_batches) ms per call: 37.07 ms.
    
    RustyLab is 0.96x slower.
    
    ---- BETA SF ----
    
    RustyLab µs per call: 39298.68 µs.
    RustyLab ms per call: 39.30 ms.
    
    SciPy (map_batches) µs per call: 545469.10 µs.
    SciPy (map_batches) ms per call: 545.47 ms.
    
    RustyLab is 13.88x quicker.
    
    ---- BETA PPF ----
    
    RustyLab µs per call: 61340.15 µs.
    RustyLab ms per call: 61.34 ms.
    
    SciPy (map_batches) µs per call: 527286.58 µs.
    SciPy (map_batches) ms per call: 527.29 ms.
    
    RustyLab is 8.60x quicker.
    
    ---- BETA ISF ----
    
    RustyLab µs per call: 65114.77 µs.
    RustyLab ms per call: 65.11 ms.
    
    SciPy (map_batches) µs per call: 531723.45 µs.
    SciPy (map_batches) ms per call: 531.72 ms.
    
    RustyLab is 8.17x quicker.
    
    ---- BINOM PMF ----
    
    RustyLab µs per call: 7707.32 µs.
    RustyLab ms per call: 7.71 ms.
    
    SciPy (map_batches) µs per call: 74671.48 µs.
    SciPy (map_batches) ms per call: 74.67 ms.
    
    RustyLab is 9.69x quicker.
    
    ---- BINOM CDF ----
    
    RustyLab µs per call: 69324.48 µs.
    RustyLab ms per call: 69.32 ms.
    
    SciPy (map_batches) µs per call: 50302.38 µs.
    SciPy (map_batches) ms per call: 50.30 ms.
    
    RustyLab is 0.73x slower.
    
    ---- BINOM SF ----
    
    RustyLab µs per call: 75273.19 µs.
    RustyLab ms per call: 75.27 ms.
    
    SciPy (map_batches) µs per call: 50175.42 µs.
    SciPy (map_batches) ms per call: 50.18 ms.
    
    RustyLab is 0.67x slower.
    
    ---- BINOM PPF ----
    
    RustyLab µs per call: 238597.57 µs.
    RustyLab ms per call: 238.60 ms.
    
    SciPy (map_batches) µs per call: 278203.45 µs.
    SciPy (map_batches) ms per call: 278.20 ms.
    
    RustyLab is 1.17x quicker.
    
    ---- BINOM ISF ----
    
    RustyLab µs per call: 377975.42 µs.
    RustyLab ms per call: 377.98 ms.
    
    SciPy (map_batches) µs per call: 278261.33 µs.
    SciPy (map_batches) ms per call: 278.26 ms.
    
    RustyLab is 0.74x slower.
    
    ---- CAUCHY PDF ----
    
    RustyLab µs per call: 1144.16 µs.
    RustyLab ms per call: 1.14 ms.
    
    SciPy (map_batches) µs per call: 10237.84 µs.
    SciPy (map_batches) ms per call: 10.24 ms.
    
    RustyLab is 8.95x quicker.
    
    ---- CAUCHY CDF ----
    
    RustyLab µs per call: 2441.32 µs.
    RustyLab ms per call: 2.44 ms.
    
    SciPy (map_batches) µs per call: 13506.10 µs.
    SciPy (map_batches) ms per call: 13.51 ms.
    
    RustyLab is 5.53x quicker.
    
    ---- CAUCHY SF ----
    
    RustyLab µs per call: 2379.11 µs.
    RustyLab ms per call: 2.38 ms.
    
    SciPy (map_batches) µs per call: 11314.62 µs.
    SciPy (map_batches) ms per call: 11.31 ms.
    
    RustyLab is 4.76x quicker.
    
    ---- CAUCHY PPF ----
    
    RustyLab µs per call: 2395.14 µs.
    RustyLab ms per call: 2.40 ms.
    
    SciPy (map_batches) µs per call: 27525.91 µs.
    SciPy (map_batches) ms per call: 27.53 ms.
    
    RustyLab is 11.49x quicker.
    
    ---- CAUCHY ISF ----
    
    RustyLab µs per call: 2744.39 µs.
    RustyLab ms per call: 2.74 ms.
    
    SciPy (map_batches) µs per call: 29346.12 µs.
    SciPy (map_batches) ms per call: 29.35 ms.
    
    RustyLab is 10.69x quicker.
    
    ---- CHI2 PDF ----
    
    RustyLab µs per call: 26822.40 µs.
    RustyLab ms per call: 26.82 ms.
    
    SciPy (map_batches) µs per call: 21296.47 µs.
    SciPy (map_batches) ms per call: 21.30 ms.
    
    RustyLab is 0.79x slower.
    
    ---- CHI2 CDF ----
    
    RustyLab µs per call: 20806.10 µs.
    RustyLab ms per call: 20.81 ms.
    
    SciPy (map_batches) µs per call: 51196.80 µs.
    SciPy (map_batches) ms per call: 51.20 ms.
    
    RustyLab is 2.46x quicker.
    
    ---- CHI2 SF ----
    
    RustyLab µs per call: 21082.06 µs.
    RustyLab ms per call: 21.08 ms.
    
    SciPy (map_batches) µs per call: 49726.67 µs.
    SciPy (map_batches) ms per call: 49.73 ms.
    
    RustyLab is 2.36x quicker.
    
    ---- CHI2 PPF ----
    
    RustyLab µs per call: 78152.53 µs.
    RustyLab ms per call: 78.15 ms.
    
    SciPy (map_batches) µs per call: 265864.17 µs.
    SciPy (map_batches) ms per call: 265.86 ms.
    
    RustyLab is 3.40x quicker.
    
    ---- CHI2 ISF ----
    
    RustyLab µs per call: 77639.76 µs.
    RustyLab ms per call: 77.64 ms.
    
    SciPy (map_batches) µs per call: 262365.22 µs.
    SciPy (map_batches) ms per call: 262.37 ms.
    
    RustyLab is 3.38x quicker.
    
    ---- EXPON PDF ----
    
    RustyLab µs per call: 1418.42 µs.
    RustyLab ms per call: 1.42 ms.
    
    SciPy (map_batches) µs per call: 10251.29 µs.
    SciPy (map_batches) ms per call: 10.25 ms.
    
    RustyLab is 7.23x quicker.
    
    ---- EXPON CDF ----
    
    RustyLab µs per call: 1761.87 µs.
    RustyLab ms per call: 1.76 ms.
    
    SciPy (map_batches) µs per call: 15338.75 µs.
    SciPy (map_batches) ms per call: 15.34 ms.
    
    RustyLab is 8.71x quicker.
    
    ---- EXPON SF ----
    
    RustyLab µs per call: 1351.41 µs.
    RustyLab ms per call: 1.35 ms.
    
    SciPy (map_batches) µs per call: 10748.77 µs.
    SciPy (map_batches) ms per call: 10.75 ms.
    
    RustyLab is 7.95x quicker.
    
    ---- EXPON PPF ----
    
    RustyLab µs per call: 22475.12 µs.
    RustyLab ms per call: 22.48 ms.
    
    SciPy (map_batches) µs per call: 19895.84 µs.
    SciPy (map_batches) ms per call: 19.90 ms.
    
    RustyLab is 0.89x slower.
    
    ---- EXPON ISF ----
    
    RustyLab µs per call: 21990.99 µs.
    RustyLab ms per call: 21.99 ms.
    
    SciPy (map_batches) µs per call: 12050.53 µs.
    SciPy (map_batches) ms per call: 12.05 ms.
    
    RustyLab is 0.55x slower.
    
    ---- F PDF ----
    
    RustyLab µs per call: 158049.49 µs.
    RustyLab ms per call: 158.05 ms.
    
    SciPy (map_batches) µs per call: 60287.03 µs.
    SciPy (map_batches) ms per call: 60.29 ms.
    
    RustyLab is 0.38x slower.
    
    ---- F CDF ----
    
    RustyLab µs per call: 33564.61 µs.
    RustyLab ms per call: 33.56 ms.
    
    SciPy (map_batches) µs per call: 262248.44 µs.
    SciPy (map_batches) ms per call: 262.25 ms.
    
    RustyLab is 7.81x quicker.
    
    ---- F SF ----
    
    RustyLab µs per call: 34856.21 µs.
    RustyLab ms per call: 34.86 ms.
    
    SciPy (map_batches) µs per call: 266436.41 µs.
    SciPy (map_batches) ms per call: 266.44 ms.
    
    RustyLab is 7.64x quicker.
    
    ---- F PPF ----
    
    RustyLab µs per call: 158468.18 µs.
    RustyLab ms per call: 158.47 ms.
    
    SciPy (map_batches) µs per call: 920013.04 µs.
    SciPy (map_batches) ms per call: 920.01 ms.
    
    RustyLab is 5.81x quicker.
    
    ---- F ISF ----
    
    RustyLab µs per call: 161219.99 µs.
    RustyLab ms per call: 161.22 ms.
    
    SciPy (map_batches) µs per call: 918932.86 µs.
    SciPy (map_batches) ms per call: 918.93 ms.
    
    RustyLab is 5.70x quicker.
    
    ---- GAMMA PDF ----
    
    RustyLab µs per call: 27396.16 µs.
    RustyLab ms per call: 27.40 ms.
    
    SciPy (map_batches) µs per call: 21172.07 µs.
    SciPy (map_batches) ms per call: 21.17 ms.
    
    RustyLab is 0.77x slower.
    
    ---- GAMMA CDF ----
    
    RustyLab µs per call: 24712.22 µs.
    RustyLab ms per call: 24.71 ms.
    
    SciPy (map_batches) µs per call: 88504.36 µs.
    SciPy (map_batches) ms per call: 88.50 ms.
    
    RustyLab is 3.58x quicker.
    
    ---- GAMMA SF ----
    
    RustyLab µs per call: 26495.25 µs.
    RustyLab ms per call: 26.50 ms.
    
    SciPy (map_batches) µs per call: 85761.87 µs.
    SciPy (map_batches) ms per call: 85.76 ms.
    
    RustyLab is 3.24x quicker.
    
    ---- GAMMA PPF ----
    
    RustyLab µs per call: 87333.45 µs.
    RustyLab ms per call: 87.33 ms.
    
    SciPy (map_batches) µs per call: 347446.37 µs.
    SciPy (map_batches) ms per call: 347.45 ms.
    
    RustyLab is 3.98x quicker.
    
    ---- GAMMA ISF ----
    
    RustyLab µs per call: 88286.17 µs.
    RustyLab ms per call: 88.29 ms.
    
    SciPy (map_batches) µs per call: 347770.77 µs.
    SciPy (map_batches) ms per call: 347.77 ms.
    
    RustyLab is 3.94x quicker.
    
    ---- NORM PDF ----
    
    RustyLab µs per call: 1650.48 µs.
    RustyLab ms per call: 1.65 ms.
    
    SciPy (map_batches) µs per call: 10881.06 µs.
    SciPy (map_batches) ms per call: 10.88 ms.
    
    RustyLab is 6.59x quicker.
    
    ---- NORM CDF ----
    
    RustyLab µs per call: 10416.81 µs.
    RustyLab ms per call: 10.42 ms.
    
    SciPy (map_batches) µs per call: 21792.84 µs.
    SciPy (map_batches) ms per call: 21.79 ms.
    
    RustyLab is 2.09x quicker.
    
    ---- NORM SF ----
    
    RustyLab µs per call: 10487.45 µs.
    RustyLab ms per call: 10.49 ms.
    
    SciPy (map_batches) µs per call: 24204.38 µs.
    SciPy (map_batches) ms per call: 24.20 ms.
    
    RustyLab is 2.31x quicker.
    
    ---- NORM PPF ----
    
    RustyLab µs per call: 9186.49 µs.
    RustyLab ms per call: 9.19 ms.
    
    SciPy (map_batches) µs per call: 21952.27 µs.
    SciPy (map_batches) ms per call: 21.95 ms.
    
    RustyLab is 2.39x quicker.
    
    ---- NORM ISF ----
    
    RustyLab µs per call: 9517.84 µs.
    RustyLab ms per call: 9.52 ms.
    
    SciPy (map_batches) µs per call: 21991.30 µs.
    SciPy (map_batches) ms per call: 21.99 ms.
    
    RustyLab is 2.31x quicker.
    
    ---- POISSON PMF ----
    
    RustyLab µs per call: 2722.51 µs.
    RustyLab ms per call: 2.72 ms.
    
    SciPy (map_batches) µs per call: 33399.40 µs.
    SciPy (map_batches) ms per call: 33.40 ms.
    
    RustyLab is 12.27x quicker.
    
    ---- POISSON CDF ----
    
    RustyLab µs per call: 58029.93 µs.
    RustyLab ms per call: 58.03 ms.
    
    SciPy (map_batches) µs per call: 61821.22 µs.
    SciPy (map_batches) ms per call: 61.82 ms.
    
    RustyLab is 1.07x quicker.
    
    ---- POISSON SF ----
    
    RustyLab µs per call: 56737.90 µs.
    RustyLab ms per call: 56.74 ms.
    
    SciPy (map_batches) µs per call: 61086.32 µs.
    SciPy (map_batches) ms per call: 61.09 ms.
    
    RustyLab is 1.08x quicker.
    
    ---- POISSON PPF ----
    
    RustyLab µs per call: 165910.41 µs.
    RustyLab ms per call: 165.91 ms.
    
    SciPy (map_batches) µs per call: 1368491.87 µs.
    SciPy (map_batches) ms per call: 1368.49 ms.
    
    RustyLab is 8.25x quicker.
    
    ---- POISSON ISF ----
    
    RustyLab µs per call: 165197.24 µs.
    RustyLab ms per call: 165.20 ms.
    
    SciPy (map_batches) µs per call: 1363419.90 µs.
    SciPy (map_batches) ms per call: 1363.42 ms.
    
    RustyLab is 8.25x quicker.
    
    ---- RANDINT PMF ----
    
    RustyLab µs per call: 853.98 µs.
    RustyLab ms per call: 0.85 ms.
    
    SciPy (map_batches) µs per call: 13595.54 µs.
    SciPy (map_batches) ms per call: 13.60 ms.
    
    RustyLab is 15.92x quicker.
    
    ---- RANDINT CDF ----
    
    RustyLab µs per call: 824.21 µs.
    RustyLab ms per call: 0.82 ms.
    
    SciPy (map_batches) µs per call: 11673.38 µs.
    SciPy (map_batches) ms per call: 11.67 ms.
    
    RustyLab is 14.16x quicker.
    
    ---- RANDINT SF ----
    
    RustyLab µs per call: 778.15 µs.
    RustyLab ms per call: 0.78 ms.
    
    SciPy (map_batches) µs per call: 10695.56 µs.
    SciPy (map_batches) ms per call: 10.70 ms.
    
    RustyLab is 13.74x quicker.
    
    ---- RANDINT PPF ----
    
    RustyLab µs per call: 3272.60 µs.
    RustyLab ms per call: 3.27 ms.
    
    SciPy (map_batches) µs per call: 22282.67 µs.
    SciPy (map_batches) ms per call: 22.28 ms.
    
    RustyLab is 6.81x quicker.
    
    ---- RANDINT ISF ----
    
    RustyLab µs per call: 3188.32 µs.
    RustyLab ms per call: 3.19 ms.
    
    SciPy (map_batches) µs per call: 25440.90 µs.
    SciPy (map_batches) ms per call: 25.44 ms.
    
    RustyLab is 7.98x quicker.
    
    ---- T PDF ----
    
    RustyLab µs per call: 148758.34 µs.
    RustyLab ms per call: 148.76 ms.
    
    SciPy (map_batches) µs per call: 45553.98 µs.
    SciPy (map_batches) ms per call: 45.55 ms.
    
    RustyLab is 0.31x slower.
    
    ---- T CDF ----
    
    RustyLab µs per call: 27814.48 µs.
    RustyLab ms per call: 27.81 ms.
    
    SciPy (map_batches) µs per call: 180916.56 µs.
    SciPy (map_batches) ms per call: 180.92 ms.
    
    RustyLab is 6.50x quicker.
    
    ---- T SF ----
    
    RustyLab µs per call: 27240.63 µs.
    RustyLab ms per call: 27.24 ms.
    
    SciPy (map_batches) µs per call: 183594.31 µs.
    SciPy (map_batches) ms per call: 183.59 ms.
    
    RustyLab is 6.74x quicker.
    
    ---- T PPF ----
    
    RustyLab µs per call: 337616.77 µs.
    RustyLab ms per call: 337.62 ms.
    
    SciPy (map_batches) µs per call: 257797.93 µs.
    SciPy (map_batches) ms per call: 257.80 ms.
    
    RustyLab is 0.76x slower.
    
    ---- T ISF ----
    
    RustyLab µs per call: 336787.50 µs.
    RustyLab ms per call: 336.79 ms.
    
    SciPy (map_batches) µs per call: 260744.86 µs.
    SciPy (map_batches) ms per call: 260.74 ms.
    
    RustyLab is 0.77x slower.
    
    ---- UNIFORM PDF ----
    
    RustyLab µs per call: 1035.63 µs.
    RustyLab ms per call: 1.04 ms.
    
    SciPy (map_batches) µs per call: 7952.91 µs.
    SciPy (map_batches) ms per call: 7.95 ms.
    
    RustyLab is 7.68x quicker.
    
    ---- UNIFORM CDF ----
    
    RustyLab µs per call: 984.72 µs.
    RustyLab ms per call: 0.98 ms.
    
    SciPy (map_batches) µs per call: 7979.54 µs.
    SciPy (map_batches) ms per call: 7.98 ms.
    
    RustyLab is 8.10x quicker.
    
    ---- UNIFORM SF ----
    
    RustyLab µs per call: 1245.77 µs.
    RustyLab ms per call: 1.25 ms.
    
    SciPy (map_batches) µs per call: 8500.36 µs.
    SciPy (map_batches) ms per call: 8.50 ms.
    
    RustyLab is 6.82x quicker.
    
    ---- UNIFORM PPF ----
    
    RustyLab µs per call: 1114.80 µs.
    RustyLab ms per call: 1.11 ms.
    
    SciPy (map_batches) µs per call: 11380.25 µs.
    SciPy (map_batches) ms per call: 11.38 ms.
    
    RustyLab is 10.21x quicker.
    
    ---- UNIFORM ISF ----
    
    RustyLab µs per call: 1363.90 µs.
    RustyLab ms per call: 1.36 ms.
    
    SciPy (map_batches) µs per call: 11849.47 µs.
    SciPy (map_batches) ms per call: 11.85 ms.
    
    RustyLab is 8.69x quicker.
    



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

    On average, RustyLab is 20.71x quicker than alternative module(s).
    RustyLab was slower in 24 out of 273 individual tests (8.8%).

