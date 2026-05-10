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
    Benchmark execution: 09 May 2026 (23:17:14) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- BINOMIAL DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.binom.rvs(500, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.rvs(500, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# PMF 
rustylab_time_per_call = timeit(lambda: rl.binom.pmf(3, 20, 0.1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.pmf(3, 20, 0.1), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# CDF 
rustylab_time_per_call = timeit(lambda: rl.binom.cdf(3, 20, 0.1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.cdf(3, 20, 0.1), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# SF 
rustylab_time_per_call = timeit(lambda: rl.binom.sf(3, 20, 0.1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.sf(3, 20, 0.1), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# PPF 
rustylab_time_per_call = timeit(lambda: rl.binom.ppf(0.8125, 5, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.ppf(0.8125, 5, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# MEDIAN 
rustylab_time_per_call = timeit(lambda: rl.binom.median(20, 0.725), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.median(20, 0.725), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# MEAN 
rustylab_time_per_call = timeit(lambda: rl.binom.mean(20, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.mean(20, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# VARIANCE 
rustylab_time_per_call = timeit(lambda: rl.binom.var(20, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.var(20, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# STANDARD DEVIATION 
rustylab_time_per_call = timeit(lambda: rl.binom.std(100, 0.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.std(100, 0.5), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")

# CONFIDENCE INTERVAL
rustylab_time_per_call = timeit(lambda: rl.binom.interval(0.90, 20, 0.75), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.binom.interval(0.90, 20, 0.75), number = RUNS)  / RUNS

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
if ratio < 1:
    print(f"\nRustyLab is {ratio:.2f}x slower.")
else:
    print(f"\nRustyLab is {ratio:.2f}x quicker.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.47 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 56.56x quicker.
    
    RustyLab µs per call: 0.58 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.85 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 41.32x quicker.
    
    RustyLab µs per call: 1.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 52.47 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 46.11x quicker.
    
    RustyLab µs per call: 1.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.21 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 20.54x quicker.
    
    RustyLab µs per call: 2.27 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.84 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 14.49x quicker.
    
    RustyLab µs per call: 4.02 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.58 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 8.59x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.13 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 179.70x quicker.
    
    RustyLab µs per call: 0.30 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.61 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 65.34x quicker.
    
    RustyLab µs per call: 0.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.75 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 70.52x quicker.
    
    RustyLab µs per call: 8.15 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 59.37 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 7.28x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- BERNOULLI DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.bernoulli.rvs(0.5), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.bernoulli.rvs(0.5), number=RUNS) / RUNS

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
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 12.40 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 78.09x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.31 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 101.44x quicker.
    
    RustyLab µs per call: 0.27 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.20 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 73.56x quicker.
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.63 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 162.53x quicker.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 36.62 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 323.77x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 36.91 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 305.51x quicker.
    
    RustyLab µs per call: 0.32 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.14 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 62.96x quicker.
    
    RustyLab µs per call: 0.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.73 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 69.88x quicker.
    
    RustyLab µs per call: 0.26 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.94 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 79.29x quicker.
    
    RustyLab µs per call: 0.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 69.32 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 220.70x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- RANDINT DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.randint.rvs(10, 10, 5, 3), number=RUNS) / RUNS
alt_func_time_per_call = timeit(lambda: sc.randint.rvs(10, 11, 5, 3), number=RUNS) / RUNS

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
    
    RustyLab µs per call: 0.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.49 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 114.64x quicker.
    
    RustyLab µs per call: 0.24 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.19 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 116.36x quicker.
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 35.93 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 125.44x quicker.
    
    RustyLab µs per call: 0.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.59 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 109.50x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 36.31 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 265.69x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 39.60 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 341.93x quicker.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.49 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 172.24x quicker.
    
    RustyLab µs per call: 0.20 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.23 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 121.38x quicker.
    
    RustyLab µs per call: 0.20 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.76 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 126.55x quicker.
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 82.37 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 233.90x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- POISSON DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.poisson.rvs(10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.poisson.rvs(10), number = RUNS)  / RUNS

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
    
    RustyLab µs per call: 0.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 12.86 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 45.85x quicker.
    
    RustyLab µs per call: 0.43 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.75 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 52.86x quicker.
    
    RustyLab µs per call: 0.40 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 31.28 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 78.21x quicker.
    
    RustyLab µs per call: 0.62 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.35 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 39.19x quicker.
    
    RustyLab µs per call: 0.82 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.70 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 37.58x quicker.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.70 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 274.34x quicker.
    
    RustyLab µs per call: 0.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 35.23 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 113.41x quicker.
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.36 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 117.17x quicker.
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.81 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 153.80x quicker.
    
    RustyLab µs per call: 2.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 68.76 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 30.86x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- NORMAL DISTRIBUTION
#-----------------------------------------------------------------------------#

RUNS = 100
print(f"Number of runs: {RUNS}.")

# RVS
rustylab_time_per_call = timeit(lambda: rl.norm.rvs(0, 1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.norm.rvs(0, 1), number = RUNS)  / RUNS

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
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.80 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 43.80x quicker.
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.90 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 113.32x quicker.
    
    RustyLab µs per call: 0.50 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.76 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 54.99x quicker.
    
    RustyLab µs per call: 0.40 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.30 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 58.47x quicker.
    
    RustyLab µs per call: 0.50 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 34.98 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 70.40x quicker.
    
    RustyLab µs per call: 0.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.92 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 93.28x quicker.
    
    RustyLab µs per call: 0.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 57.35x quicker.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.72 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 62.55x quicker.
    
    RustyLab µs per call: 0.25 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.99 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 64.25x quicker.
    
    RustyLab µs per call: 0.42 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 64.58 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 153.51x quicker.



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

    On average, RustyLab is 108.62x quicker than alternative module(s).

