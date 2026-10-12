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
    Benchmark execution: 13 September 2026 (10:49:39) (Timezone: GMT)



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
    
    RustyLab µs per call: 82.53 µs.
    RustyLab ms per call: 0.08 ms.
    
    SciPy function µs per call: 1388.71 µs.
    SciPy function ms per call: 1.39 ms.
    
    RustyLab is 16.83x quicker.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.21 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 139.44x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.91 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 246.18x quicker.
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 31.59 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 197.82x quicker.
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 38.14 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 177.98x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.42 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 298.11x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.90 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 385.88x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.12 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 150.04x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.86 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 154.57x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.76 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 202.98x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 49.71 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 444.61x quicker.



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
    
    RustyLab µs per call: 606.34 µs.
    RustyLab ms per call: 0.61 ms.
    
    SciPy function µs per call: 5247.10 µs.
    SciPy function ms per call: 5.25 ms.
    
    RustyLab is 8.65x quicker.
    
    RustyLab µs per call: 1.89 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.13 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 13.81x quicker.
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.64 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 85.77x quicker.
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.10 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 109.00x quicker.
    
    RustyLab µs per call: 0.64 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.47 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 45.97x quicker.
    
    RustyLab µs per call: 0.61 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.39 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 44.57x quicker.
    
    RustyLab µs per call: 0.60 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.55 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 46.28x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.72 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 340.72x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.37 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 313.39x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.35 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 314.94x quicker.
    
    RustyLab µs per call: 0.82 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.52 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 71.21x quicker.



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
    
    RustyLab µs per call: 647.89 µs.
    RustyLab ms per call: 0.65 ms.
    
    SciPy function µs per call: 3682.93 µs.
    SciPy function ms per call: 3.68 ms.
    
    RustyLab is 5.68x quicker.
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.65 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 121.29x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.14 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 68.84x quicker.
    
    RustyLab µs per call: 1.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.67 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 17.34x quicker.
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.75 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 75.16x quicker.
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.80 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 78.36x quicker.
    
    RustyLab µs per call: 3.94 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.54 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 6.49x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.19 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 233.34x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.71 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 222.04x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.83 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 236.46x quicker.
    
    RustyLab µs per call: 6.14 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 56.97 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 9.27x quicker.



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
    
    RustyLab µs per call: 303.94 µs.
    RustyLab ms per call: 0.30 ms.
    
    SciPy function µs per call: 2149.59 µs.
    SciPy function ms per call: 2.15 ms.
    
    RustyLab is 7.07x quicker.
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.06 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 183.33x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.82 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 182.99x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.30 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 204.43x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.73 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 366.41x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.14 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 297.06x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.26 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 400.06x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.25 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 196.00x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.91 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 180.37x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.92 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 203.96x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.79 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 416.45x quicker.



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
    
    RustyLab µs per call: 160.25 µs.
    RustyLab ms per call: 0.16 ms.
    
    SciPy function µs per call: 911.42 µs.
    SciPy function ms per call: 0.91 ms.
    
    RustyLab is 5.69x quicker.
    
    RustyLab µs per call: 0.52 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.19 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 49.98x quicker.
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.12 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 83.54x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.65 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 56.19x quicker.
    
    RustyLab µs per call: 1.51 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.09 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 19.25x quicker.
    
    RustyLab µs per call: 1.27 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.71 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 20.29x quicker.
    
    RustyLab µs per call: 0.94 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.99 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 28.86x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.26 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 197.56x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.68 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 209.95x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.09 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 211.95x quicker.
    
    RustyLab µs per call: 2.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 59.88 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 24.12x quicker.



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
    
    RustyLab µs per call: 121.26 µs.
    RustyLab ms per call: 0.12 ms.
    
    SciPy function µs per call: 868.61 µs.
    SciPy function ms per call: 0.87 ms.
    
    RustyLab is 7.16x quicker.
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.17 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 144.63x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.62 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 172.81x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.62 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 245.28x quicker.
    
    RustyLab µs per call: 0.38 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.31 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 77.51x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.96 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 82.30x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.24 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 260.88x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.96 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 202.26x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.56 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 183.45x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.73 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 194.29x quicker.
    
    RustyLab µs per call: 0.65 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 55.87 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 85.43x quicker.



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
    
    RustyLab µs per call: 235.70 µs.
    RustyLab ms per call: 0.24 ms.
    
    SciPy function µs per call: 2491.00 µs.
    SciPy function ms per call: 2.49 ms.
    
    RustyLab is 10.57x quicker.
    
    RustyLab µs per call: 0.47 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.06 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 51.68x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.51 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 61.42x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.63 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 62.26x quicker.
    
    RustyLab µs per call: 0.94 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.53 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 30.30x quicker.
    
    RustyLab µs per call: 0.95 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.45 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 26.78x quicker.
    
    RustyLab µs per call: 0.99 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.41 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 25.56x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 179.60x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.19 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 171.46x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.28 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 189.47x quicker.
    
    RustyLab µs per call: 2.46 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 53.41 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 21.75x quicker.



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
    
    RustyLab µs per call: 101.67 µs.
    RustyLab ms per call: 0.10 ms.
    
    SciPy function µs per call: 1255.82 µs.
    SciPy function ms per call: 1.26 ms.
    
    RustyLab is 12.35x quicker.
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.22 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 103.96x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.60 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 76.56x quicker.
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.98 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 90.33x quicker.
    
    RustyLab µs per call: 0.18 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 31.38 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 178.67x quicker.
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 47.92 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 252.28x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 45.54 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 399.80x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.03 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 141.50x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.87 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 203.14x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.81 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 216.72x quicker.
    
    RustyLab µs per call: 0.58 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 87.86 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 151.43x quicker.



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
    
    RustyLab µs per call: 617.17 µs.
    RustyLab ms per call: 0.62 ms.
    
    SciPy function µs per call: 5006.45 µs.
    SciPy function ms per call: 5.01 ms.
    
    RustyLab is 8.11x quicker.
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.40 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 129.65x quicker.
    
    RustyLab µs per call: 0.39 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.84 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 55.78x quicker.
    
    RustyLab µs per call: 0.32 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.46 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 60.88x quicker.
    
    RustyLab µs per call: 1.76 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.59 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.13x quicker.
    
    RustyLab µs per call: 1.71 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.69 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.57x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.72 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 325.60x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 35.14 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 447.37x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.43 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 453.97x quicker.
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.91 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 468.91x quicker.
    
    RustyLab µs per call: 3.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.66 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 17.88x quicker.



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
    
    RustyLab µs per call: 102.29 µs.
    RustyLab ms per call: 0.10 ms.
    
    SciPy function µs per call: 732.51 µs.
    SciPy function ms per call: 0.73 ms.
    
    RustyLab is 7.16x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.72 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 209.80x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.31 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 219.09x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.69 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 298.23x quicker.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.70 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 221.84x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.94 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 285.14x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.94 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 358.06x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.44 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 215.20x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.33 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 287.64x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.56 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 297.06x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 67.95 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 563.32x quicker.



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
    
    RustyLab µs per call: 278.44 µs.
    RustyLab ms per call: 0.28 ms.
    
    SciPy function µs per call: 3914.51 µs.
    SciPy function ms per call: 3.91 ms.
    
    RustyLab is 14.06x quicker.
    
    RustyLab µs per call: 1.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 59.02 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 45.18x quicker.
    
    RustyLab µs per call: 0.53 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.30 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 44.17x quicker.
    
    RustyLab µs per call: 0.46 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.06 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 65.55x quicker.
    
    RustyLab µs per call: 5.13 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 24.21 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 4.72x quicker.
    
    RustyLab µs per call: 5.20 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 24.61 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 4.73x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.91 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 262.79x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 77.43 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 908.19x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 73.97 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 831.37x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 74.47 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 895.57x quicker.
    
    RustyLab µs per call: 9.76 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 52.51 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 5.38x quicker.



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
    
    RustyLab µs per call: 145.46 µs.
    RustyLab ms per call: 0.15 ms.
    
    SciPy function µs per call: 462.90 µs.
    SciPy function ms per call: 0.46 ms.
    
    RustyLab is 3.18x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.11 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 75.61x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.48 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 161.70x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.19 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 140.66x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.90 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 267.17x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.91 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 286.73x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.62 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 318.31x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.87 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 158.95x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.57 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 186.75x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.56 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 186.30x quicker.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 54.71 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 429.63x quicker.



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

    On average, RustyLab is 174.24x quicker than alternative module(s).
    RustyLab was slower in 0 out of 132 individual tests (0.0%).

