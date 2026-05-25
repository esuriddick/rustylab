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
    Benchmark execution: 25 May 2026 (09:56:10) (Timezone: GMT)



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
    
    RustyLab µs per call: 813.65 µs.
    RustyLab ms per call: 0.81 ms.
    
    SciPy function µs per call: 1332.62 µs.
    SciPy function ms per call: 1.33 ms.
    
    RustyLab is 1.64x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.15 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 95.78x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.27 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 55.83x quicker.
    
    RustyLab µs per call: 0.18 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.66 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 129.25x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.18 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 386.72x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.31 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 293.44x quicker.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.18 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 69.61x quicker.
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.09 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 59.20x quicker.
    
    RustyLab µs per call: 0.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.01 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 70.61x quicker.
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 53.51 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 183.25x quicker.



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
    
    RustyLab µs per call: 1583.86 µs.
    RustyLab ms per call: 1.58 ms.
    
    SciPy function µs per call: 3651.27 µs.
    SciPy function ms per call: 3.65 ms.
    
    RustyLab is 2.31x quicker.
    
    RustyLab µs per call: 0.57 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.08 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 42.38x quicker.
    
    RustyLab µs per call: 0.98 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.81 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 30.48x quicker.
    
    RustyLab µs per call: 1.04 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.84 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 21.90x quicker.
    
    RustyLab µs per call: 1.98 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.04 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 14.64x quicker.
    
    RustyLab µs per call: 3.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.63 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 8.76x quicker.
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.10 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 238.00x quicker.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.69 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 78.47x quicker.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.58 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 79.19x quicker.
    
    RustyLab µs per call: 6.04 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 60.83 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 10.07x quicker.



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
```

    Number of runs: 100.
    
    RustyLab µs per call: 1373.38 µs.
    RustyLab ms per call: 1.37 ms.
    
    SciPy function µs per call: 960.79 µs.
    SciPy function ms per call: 0.96 ms.
    
    RustyLab is 0.70x slower.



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
```

    Number of runs: 100.
    
    RustyLab µs per call: 1462.98 µs.
    RustyLab ms per call: 1.46 ms.
    
    SciPy function µs per call: 842.55 µs.
    SciPy function ms per call: 0.84 ms.
    
    RustyLab is 0.58x slower.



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
```

    Number of runs: 100.
    
    RustyLab µs per call: 1461.14 µs.
    RustyLab ms per call: 1.46 ms.
    
    SciPy function µs per call: 2424.51 µs.
    SciPy function ms per call: 2.42 ms.
    
    RustyLab is 1.66x quicker.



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
    
    RustyLab µs per call: 1317.65 µs.
    RustyLab ms per call: 1.32 ms.
    
    SciPy function µs per call: 1246.68 µs.
    SciPy function ms per call: 1.25 ms.
    
    RustyLab is 0.95x slower.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.65 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 99.22x quicker.
    
    RustyLab µs per call: 0.43 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.99 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 50.63x quicker.
    
    RustyLab µs per call: 0.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.59 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 66.01x quicker.
    
    RustyLab µs per call: 0.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.64 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 91.14x quicker.
    
    RustyLab µs per call: 0.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.31 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 118.20x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.93 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 68.09x quicker.
    
    RustyLab µs per call: 0.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.83 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 64.65x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.40 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 75.36x quicker.
    
    RustyLab µs per call: 0.41 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 61.35 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 150.10x quicker.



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
    
    RustyLab µs per call: 991.35 µs.
    RustyLab ms per call: 0.99 ms.
    
    SciPy function µs per call: 4817.45 µs.
    SciPy function ms per call: 4.82 ms.
    
    RustyLab is 4.86x quicker.
    
    RustyLab µs per call: 0.40 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.55 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 61.83x quicker.
    
    RustyLab µs per call: 0.42 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.07 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 76.08x quicker.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.82 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 62.48x quicker.
    
    RustyLab µs per call: 0.77 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.68 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 35.83x quicker.
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.73 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 379.02x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.41 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 129.42x quicker.
    
    RustyLab µs per call: 0.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.26 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 132.50x quicker.
    
    RustyLab µs per call: 0.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 38.93 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 225.65x quicker.
    
    RustyLab µs per call: 2.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 67.08 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 30.05x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- RANDINT DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.randint.rvs(10, 10, 5, size = 100000), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.rvs(10, 11, 5, size = 100000), number=RUNS) / RUNS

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
    
    RustyLab µs per call: 563.77 µs.
    RustyLab ms per call: 0.56 ms.
    
    SciPy function µs per call: 73.33 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 0.13x slower.
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.49 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 122.97x quicker.
    
    RustyLab µs per call: 0.20 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.19 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 140.85x quicker.
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.35 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 112.14x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.90 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 306.94x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.65 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 351.18x quicker.
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 243.26x quicker.
    
    RustyLab µs per call: 0.18 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.72 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 141.18x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.94 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 91.26x quicker.
    
    RustyLab µs per call: 0.32 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 73.29 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 232.23x quicker.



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
```

    Number of runs: 100.
    
    RustyLab µs per call: 2091.75 µs.
    RustyLab ms per call: 2.09 ms.
    
    SciPy function µs per call: 3695.98 µs.
    SciPy function ms per call: 3.70 ms.
    
    RustyLab is 1.77x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - OVERVIEW
#-----------------------------------------------------------------------------#
ratio = np.mean(benchmark_results)
if ratio < 1:
    print(f"On average, RustyLab is {ratio:.2f}x slower than alternative module(s).")
else:
    print(f"On average, RustyLab is {ratio:.2f}x quicker than alternative module(s).")
```

    On average, RustyLab is 102.60x quicker than alternative module(s).

