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
import rustylab.stats as rl
import scipy.stats as sc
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
    Benchmark execution: 01 November 2026 (11:18:13) (Timezone: GMT)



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
    
    RustyLab µs per call: 109.18 µs.
    RustyLab ms per call: 0.11 ms.
    
    SciPy function µs per call: 1448.89 µs.
    SciPy function ms per call: 1.45 ms.
    
    RustyLab is 13.27x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.53 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 219.39x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.43 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 166.04x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.75 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 212.66x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.39 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 310.72x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.61 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 225.38x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.83 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 205.24x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.69 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 214.03x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.59 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 194.91x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.80 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 175.27x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 54.20 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 456.93x quicker.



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
    
    RustyLab µs per call: 744.93 µs.
    RustyLab ms per call: 0.74 ms.
    
    SciPy function µs per call: 5143.23 µs.
    SciPy function ms per call: 5.14 ms.
    
    RustyLab is 6.90x quicker.
    
    RustyLab µs per call: 1.89 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.88 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 13.72x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.16 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 90.37x quicker.
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.55 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 110.58x quicker.
    
    RustyLab µs per call: 0.63 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.27 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 46.39x quicker.
    
    RustyLab µs per call: 0.62 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.32 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 44.23x quicker.
    
    RustyLab µs per call: 0.61 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.78 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 45.76x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.61 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 304.56x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.31 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 323.00x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.00 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 319.35x quicker.
    
    RustyLab µs per call: 0.83 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.83 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 71.01x quicker.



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
    
    RustyLab µs per call: 734.48 µs.
    RustyLab ms per call: 0.73 ms.
    
    SciPy function µs per call: 3756.97 µs.
    SciPy function ms per call: 3.76 ms.
    
    RustyLab is 5.12x quicker.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.56 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 111.87x quicker.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.52 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 65.55x quicker.
    
    RustyLab µs per call: 1.38 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.77 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 16.46x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.78 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 76.77x quicker.
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.05 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 79.13x quicker.
    
    RustyLab µs per call: 3.97 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.15 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 8.59x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.29 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 198.29x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.63 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 205.67x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.53 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 220.40x quicker.
    
    RustyLab µs per call: 6.16 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 54.87 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 8.91x quicker.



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
    
    RustyLab µs per call: 341.59 µs.
    RustyLab ms per call: 0.34 ms.
    
    SciPy function µs per call: 2120.24 µs.
    SciPy function ms per call: 2.12 ms.
    
    RustyLab is 6.21x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.07 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 200.67x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.74 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 171.93x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.67 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 188.45x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.44 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 320.31x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.62 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 295.21x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.12 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 343.46x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.99 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 209.01x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.77 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 205.28x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.89 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 213.79x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 56.66 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 417.05x quicker.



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
    
    RustyLab µs per call: 223.25 µs.
    RustyLab ms per call: 0.22 ms.
    
    SciPy function µs per call: 951.99 µs.
    SciPy function ms per call: 0.95 ms.
    
    RustyLab is 4.26x quicker.
    
    RustyLab µs per call: 0.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.41 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 55.52x quicker.
    
    RustyLab µs per call: 0.45 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.88 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 46.04x quicker.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.66 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 55.26x quicker.
    
    RustyLab µs per call: 1.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.78 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 28.98x quicker.
    
    RustyLab µs per call: 1.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.45 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 24.86x quicker.
    
    RustyLab µs per call: 0.99 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.38 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 27.55x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.49 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 213.39x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.90 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 198.99x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.01 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 180.99x quicker.
    
    RustyLab µs per call: 2.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 67.54 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 32.16x quicker.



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
    
    RustyLab µs per call: 164.22 µs.
    RustyLab ms per call: 0.16 ms.
    
    SciPy function µs per call: 900.11 µs.
    SciPy function ms per call: 0.90 ms.
    
    RustyLab is 5.48x quicker.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.08 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 149.81x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.84 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 183.57x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.81 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 250.58x quicker.
    
    RustyLab µs per call: 0.39 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.88 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 68.68x quicker.
    
    RustyLab µs per call: 0.38 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.90 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 68.71x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.41 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 327.99x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.41 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 160.43x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.87 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 187.92x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.53 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 189.57x quicker.
    
    RustyLab µs per call: 0.65 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 59.16 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 90.40x quicker.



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
    
    RustyLab µs per call: 262.90 µs.
    RustyLab ms per call: 0.26 ms.
    
    SciPy function µs per call: 2620.51 µs.
    SciPy function ms per call: 2.62 ms.
    
    RustyLab is 9.97x quicker.
    
    RustyLab µs per call: 0.47 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.99 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 55.61x quicker.
    
    RustyLab µs per call: 0.38 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.92 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 57.51x quicker.
    
    RustyLab µs per call: 0.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 61.09x quicker.
    
    RustyLab µs per call: 0.96 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.11 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 30.44x quicker.
    
    RustyLab µs per call: 0.97 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.22 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 27.02x quicker.
    
    RustyLab µs per call: 1.00 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.63 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 27.59x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.35 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 330.10x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.97 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 248.92x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.38 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 189.71x quicker.
    
    RustyLab µs per call: 2.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 63.32 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 29.15x quicker.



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
    
    RustyLab µs per call: 141.85 µs.
    RustyLab ms per call: 0.14 ms.
    
    SciPy function µs per call: 1291.41 µs.
    SciPy function ms per call: 1.29 ms.
    
    RustyLab is 9.10x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.73 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 168.05x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.02 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 77.23x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.10 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 123.35x quicker.
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 42.31 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 224.50x quicker.
    
    RustyLab µs per call: 0.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.82 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 189.70x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.30 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 263.01x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.14 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 155.02x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.23 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 177.14x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 121.81x quicker.
    
    RustyLab µs per call: 0.58 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 56.84 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 97.79x quicker.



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
    
    RustyLab µs per call: 624.06 µs.
    RustyLab ms per call: 0.62 ms.
    
    SciPy function µs per call: 4943.58 µs.
    SciPy function ms per call: 4.94 ms.
    
    RustyLab is 7.92x quicker.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.84 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 151.81x quicker.
    
    RustyLab µs per call: 0.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.99 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 67.38x quicker.
    
    RustyLab µs per call: 0.32 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.99 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 65.23x quicker.
    
    RustyLab µs per call: 1.74 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.55 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.23x quicker.
    
    RustyLab µs per call: 1.74 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.80 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.40x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.49 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 360.86x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 35.98 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 411.38x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 37.53 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 479.12x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.78 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 395.00x quicker.
    
    RustyLab µs per call: 2.88 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 60.26 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 20.94x quicker.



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
alt_func_time_per_call = timeit(lambda: sc.randint.std(2, 4), number=RUNS) / RUNS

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
    
    RustyLab µs per call: 109.25 µs.
    RustyLab ms per call: 0.11 ms.
    
    SciPy function µs per call: 766.98 µs.
    SciPy function ms per call: 0.77 ms.
    
    RustyLab is 7.02x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.21 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 199.90x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.84 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 274.63x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.48 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 328.38x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.62 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 243.87x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 35.08 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 255.03x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.04 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 276.91x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.55 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 216.40x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.49 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 178.53x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.62 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 213.50x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 71.33 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 498.90x quicker.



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
    
    RustyLab µs per call: 271.15 µs.
    RustyLab ms per call: 0.27 ms.
    
    SciPy function µs per call: 4012.98 µs.
    SciPy function ms per call: 4.01 ms.
    
    RustyLab is 14.80x quicker.
    
    RustyLab µs per call: 1.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 79.29 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 58.37x quicker.
    
    RustyLab µs per call: 0.57 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.69 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 39.78x quicker.
    
    RustyLab µs per call: 0.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.80 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 47.54x quicker.
    
    RustyLab µs per call: 1.52 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.01 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 22.44x quicker.
    
    RustyLab µs per call: 1.58 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.95 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 19.57x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.17 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 201.20x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 78.77 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 758.19x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 75.74 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 756.72x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 74.94 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 785.75x quicker.
    
    RustyLab µs per call: 9.71 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 53.45 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 5.50x quicker.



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
    
    RustyLab µs per call: 163.51 µs.
    RustyLab ms per call: 0.16 ms.
    
    SciPy function µs per call: 474.51 µs.
    SciPy function ms per call: 0.47 ms.
    
    RustyLab is 2.90x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.40 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 77.00x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.17 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 161.66x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.00 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 165.39x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.61 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 260.03x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.21 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 261.64x quicker.
    
    RustyLab µs per call: 0.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 31.80 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 192.27x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.76 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 137.89x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.78 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 191.71x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.47 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 133.49x quicker.
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 54.96 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 291.62x quicker.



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

    On average, RustyLab is 93.85x quicker than alternative module(s).
    RustyLab was slower in 0 out of 132 individual tests (0.0%).

