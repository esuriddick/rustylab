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
import rustylab.special as rl
import scipy
import scipy.special as sc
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
    Benchmark execution: 15 December 2026 (09:49:30) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION GAMMA
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.gamma(10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gamma(10), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.16 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 9.14x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION LGAMMA
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.lgamma(10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gammaln(10), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.03 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 8.19x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION DIGAMMA
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.digamma(5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.digamma(5), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.92 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 8.57x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION GAMMAINC
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.gammainc(1.5, 2.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gammainc(1.5, 2.5), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.37 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.12 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.01x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION GAMMAINCC
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.gammaincc(1.5, 2.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gammaincc(1.5, 2.5), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.89 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.45x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION GAMMAINCINV
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.gammaincinv(1.5, 0.765), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gammaincinv(1.5, 0.765), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 1.00 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.27 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.27x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION GAMMAINCCINV
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.gammainccinv(1.5, 0.765), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gammainccinv(1.5, 0.765), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.98 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.04 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.06x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION BETA
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.beta(1, 20), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.beta(1, 20), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.94 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 6.62x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION LBETA
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.lbeta(1, 20), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.betaln(1, 20), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.19 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 5.51x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION BETAINC
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.betainc(1.5, 5, 0.765), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.betainc(1.5, 5, 0.765), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.15 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.74x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION BETAINCC
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.betaincc(1.5, 5, 0.765), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.betaincc(1.5, 5, 0.765), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.43 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.93 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 6.78x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION BETAINCINV
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.betaincinv(1.5, 5, 0.765), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.betaincinv(1.5, 5, 0.765), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 1.93 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.33 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.20x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION BETAINCCINV
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.betainccinv(1.5, 5, 0.765), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.betainccinv(1.5, 5, 0.765), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.80 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.60 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.01x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION FACTORIAL
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.factorial(10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.factorial(10), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 4.75 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 41.43x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION LFACTORIAL
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.lfactorial(10), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.gammaln(10 + 1), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.83 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 7.20x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION ERF
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.erf(1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.erf(1), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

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
    
    SciPy function µs per call: 0.81 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.22x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION ERFC
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.erfc(1), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.erfc(1), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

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
    
    SciPy function µs per call: 0.89 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.50x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION LOGIT
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.logit(0.25), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.logit(0.25), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.20 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.72x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION EXPIT
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.expit(-2.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.expit(-2.0), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")
```

    Number of runs: 100.
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.19 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.24x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION LOG_EXPIT
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.log_expit(-2.0), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.log_expit(-2.0), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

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
    
    SciPy function µs per call: 0.27 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.67x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- ALL FUNCTIONS - PL.SERIES - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
n = 1_000_000
rng = np.random.default_rng(0)
data = pl.DataFrame({
    "x": rng.uniform(0.1, 20.0, n),     # gamma family
    "a": rng.uniform(0.5, 10.0, n),     # shape parameters
    "b": rng.uniform(0.5, 10.0, n),
    "p": rng.uniform(0.001, 0.999, n),  # probabilities, for the inverses and logit
    "z": rng.normal(0.0, 3.0, n),       # erf family and expit
    "k": rng.integers(0, 170, n),       # factorial, below where it overflows
})

# RustyLab function: (SciPy function, argument columns)
FUNCTIONS = {
    "gamma":        (sc.gamma,        ("x",)),
    "lgamma":       (sc.gammaln,      ("x",)),
    "digamma":      (sc.digamma,      ("x",)),
    "gammainc":     (sc.gammainc,     ("a", "x")),
    "gammaincc":    (sc.gammaincc,    ("a", "x")),
    "gammaincinv":  (sc.gammaincinv,  ("a", "p")),
    "gammainccinv": (sc.gammainccinv, ("a", "p")),
    "beta":         (sc.beta,         ("a", "b")),
    "lbeta":        (sc.betaln,       ("a", "b")),
    "betainc":      (sc.betainc,      ("a", "b", "p")),
    "betaincc":     (sc.betaincc,     ("a", "b", "p")),
    "betaincinv":   (sc.betaincinv,   ("a", "b", "p")),
    "betainccinv":  (sc.betainccinv,  ("a", "b", "p")),
    "factorial":    (sc.factorial,    ("k",)),
    "lfactorial":   (lambda k: sc.gammaln(k + 1), ("k",)),
    "erf":          (sc.erf,          ("z",)),
    "erfc":         (sc.erfc,         ("z",)),
    "logit":        (sc.logit,        ("p",)),
    "expit":        (sc.expit,        ("z",)),
    "log_expit":    (sc.log_expit,    ("z",)),
}

RUNS = 5
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for name, (sc_func, columns) in FUNCTIONS.items():
    rl_func = getattr(rl, name)

    # Hoisted out of the timing: converting the columns would otherwise dominate it.
    series = [data[c] for c in columns]
    arrays = [s.to_numpy() for s in series]

    # Doubles as a correctness check, and warms both functions before the first run.
    assert np.allclose(rl_func(*series).to_numpy(), sc_func(*arrays), rtol = 1e-9, equal_nan = True), name

    rustylab_time_per_call = timeit(lambda: rl_func(*series), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc_func(*arrays), number = RUNS) / RUNS

    print(f"---- {name.upper()} ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 5. Rows per call: 1,000,000.
    ---- GAMMA ----
    
    RustyLab µs per call: 37962.82 µs.
    RustyLab ms per call: 37.96 ms.
    
    SciPy function µs per call: 18647.79 µs.
    SciPy function ms per call: 18.65 ms.
    
    RustyLab is 0.49x slower.
    
    ---- LGAMMA ----
    
    RustyLab µs per call: 5900.60 µs.
    RustyLab ms per call: 5.90 ms.
    
    SciPy function µs per call: 18239.40 µs.
    SciPy function ms per call: 18.24 ms.
    
    RustyLab is 3.09x quicker.
    
    ---- DIGAMMA ----
    
    RustyLab µs per call: 1911.31 µs.
    RustyLab ms per call: 1.91 ms.
    
    SciPy function µs per call: 15518.32 µs.
    SciPy function ms per call: 15.52 ms.
    
    RustyLab is 8.12x quicker.
    
    ---- GAMMAINC ----
    
    RustyLab µs per call: 62361.52 µs.
    RustyLab ms per call: 62.36 ms.
    
    SciPy function µs per call: 82438.79 µs.
    SciPy function ms per call: 82.44 ms.
    
    RustyLab is 1.32x quicker.
    
    ---- GAMMAINCC ----
    
    RustyLab µs per call: 64290.89 µs.
    RustyLab ms per call: 64.29 ms.
    
    SciPy function µs per call: 82157.18 µs.
    SciPy function ms per call: 82.16 ms.
    
    RustyLab is 1.28x quicker.
    
    ---- GAMMAINCINV ----
    
    RustyLab µs per call: 127580.39 µs.
    RustyLab ms per call: 127.58 ms.
    
    SciPy function µs per call: 355366.22 µs.
    SciPy function ms per call: 355.37 ms.
    
    RustyLab is 2.79x quicker.
    
    ---- GAMMAINCCINV ----
    
    RustyLab µs per call: 131556.20 µs.
    RustyLab ms per call: 131.56 ms.
    
    SciPy function µs per call: 403118.07 µs.
    SciPy function ms per call: 403.12 ms.
    
    RustyLab is 3.06x quicker.
    
    ---- BETA ----
    
    RustyLab µs per call: 120693.24 µs.
    RustyLab ms per call: 120.69 ms.
    
    SciPy function µs per call: 46751.78 µs.
    SciPy function ms per call: 46.75 ms.
    
    RustyLab is 0.39x slower.
    
    ---- LBETA ----
    
    RustyLab µs per call: 15691.68 µs.
    RustyLab ms per call: 15.69 ms.
    
    SciPy function µs per call: 49680.64 µs.
    SciPy function ms per call: 49.68 ms.
    
    RustyLab is 3.17x quicker.
    
    ---- BETAINC ----
    
    RustyLab µs per call: 63195.43 µs.
    RustyLab ms per call: 63.20 ms.
    
    SciPy function µs per call: 266265.14 µs.
    SciPy function ms per call: 266.27 ms.
    
    RustyLab is 4.21x quicker.
    
    ---- BETAINCC ----
    
    RustyLab µs per call: 61248.88 µs.
    RustyLab ms per call: 61.25 ms.
    
    SciPy function µs per call: 3191652.84 µs.
    SciPy function ms per call: 3191.65 ms.
    
    RustyLab is 52.11x quicker.
    
    ---- BETAINCINV ----
    
    RustyLab µs per call: 178053.23 µs.
    RustyLab ms per call: 178.05 ms.
    
    SciPy function µs per call: 1134793.94 µs.
    SciPy function ms per call: 1134.79 ms.
    
    RustyLab is 6.37x quicker.
    
    ---- BETAINCCINV ----
    
    RustyLab µs per call: 189065.10 µs.
    RustyLab ms per call: 189.07 ms.
    
    SciPy function µs per call: 1129302.09 µs.
    SciPy function ms per call: 1129.30 ms.
    
    RustyLab is 5.97x quicker.
    
    ---- FACTORIAL ----
    
    RustyLab µs per call: 1450.07 µs.
    RustyLab ms per call: 1.45 ms.
    
    SciPy function µs per call: 30834.24 µs.
    SciPy function ms per call: 30.83 ms.
    
    RustyLab is 21.26x quicker.
    
    ---- LFACTORIAL ----
    
    RustyLab µs per call: 1249.71 µs.
    RustyLab ms per call: 1.25 ms.
    
    SciPy function µs per call: 10148.90 µs.
    SciPy function ms per call: 10.15 ms.
    
    RustyLab is 8.12x quicker.
    
    ---- ERF ----
    
    RustyLab µs per call: 9101.48 µs.
    RustyLab ms per call: 9.10 ms.
    
    SciPy function µs per call: 12881.36 µs.
    SciPy function ms per call: 12.88 ms.
    
    RustyLab is 1.42x quicker.
    
    ---- ERFC ----
    
    RustyLab µs per call: 9501.78 µs.
    RustyLab ms per call: 9.50 ms.
    
    SciPy function µs per call: 12773.45 µs.
    SciPy function ms per call: 12.77 ms.
    
    RustyLab is 1.34x quicker.
    
    ---- LOGIT ----
    
    RustyLab µs per call: 1470.64 µs.
    RustyLab ms per call: 1.47 ms.
    
    SciPy function µs per call: 10517.04 µs.
    SciPy function ms per call: 10.52 ms.
    
    RustyLab is 7.15x quicker.
    
    ---- EXPIT ----
    
    RustyLab µs per call: 1111.74 µs.
    RustyLab ms per call: 1.11 ms.
    
    SciPy function µs per call: 4413.81 µs.
    SciPy function ms per call: 4.41 ms.
    
    RustyLab is 3.97x quicker.
    
    ---- LOG_EXPIT ----
    
    RustyLab µs per call: 1665.67 µs.
    RustyLab ms per call: 1.67 ms.
    
    SciPy function µs per call: 13233.68 µs.
    SciPy function ms per call: 13.23 ms.
    
    RustyLab is 7.94x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- ALL FUNCTIONS - EXPRESSION - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
# `rustylab.expr.special` against what a Polars user writes to call SciPy from a query:
# `map_batches`, which hands the columns over as NumPy arrays.
RUNS = 5
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for name, (sc_func, columns) in FUNCTIONS.items():
    expr_func = getattr(expr.special, name)
    rustylab_query = lambda: data.select(expr_func(*columns).alias("out"))
    scipy_query = lambda: data.select(
        pl.map_batches(list(columns), lambda s: pl.Series(sc_func(*[c.to_numpy() for c in s])), return_dtype = pl.Float64).alias("out")
    )

    # Doubles as a correctness check, and warms both queries before the first run.
    assert np.allclose(rustylab_query()["out"].to_numpy(), scipy_query()["out"].to_numpy(), rtol = 1e-9, equal_nan = True), name

    rustylab_time_per_call = timeit(rustylab_query, number = RUNS) / RUNS
    alt_func_time_per_call = timeit(scipy_query, number = RUNS) / RUNS

    print(f"---- {name.upper()} ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy (map_batches) µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy (map_batches) ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 5. Rows per call: 1,000,000.
    ---- GAMMA ----
    
    RustyLab µs per call: 44628.94 µs.
    RustyLab ms per call: 44.63 ms.
    
    SciPy (map_batches) µs per call: 18730.66 µs.
    SciPy (map_batches) ms per call: 18.73 ms.
    
    RustyLab is 0.42x slower.
    
    ---- LGAMMA ----
    
    RustyLab µs per call: 5384.93 µs.
    RustyLab ms per call: 5.38 ms.
    
    SciPy (map_batches) µs per call: 18930.67 µs.
    SciPy (map_batches) ms per call: 18.93 ms.
    
    RustyLab is 3.52x quicker.
    
    ---- DIGAMMA ----
    
    RustyLab µs per call: 2028.84 µs.
    RustyLab ms per call: 2.03 ms.
    
    SciPy (map_batches) µs per call: 15785.38 µs.
    SciPy (map_batches) ms per call: 15.79 ms.
    
    RustyLab is 7.78x quicker.
    
    ---- GAMMAINC ----
    
    RustyLab µs per call: 61305.46 µs.
    RustyLab ms per call: 61.31 ms.
    
    SciPy (map_batches) µs per call: 80315.08 µs.
    SciPy (map_batches) ms per call: 80.32 ms.
    
    RustyLab is 1.31x quicker.
    
    ---- GAMMAINCC ----
    
    RustyLab µs per call: 61746.75 µs.
    RustyLab ms per call: 61.75 ms.
    
    SciPy (map_batches) µs per call: 81540.91 µs.
    SciPy (map_batches) ms per call: 81.54 ms.
    
    RustyLab is 1.32x quicker.
    
    ---- GAMMAINCINV ----
    
    RustyLab µs per call: 129255.90 µs.
    RustyLab ms per call: 129.26 ms.
    
    SciPy (map_batches) µs per call: 353309.63 µs.
    SciPy (map_batches) ms per call: 353.31 ms.
    
    RustyLab is 2.73x quicker.
    
    ---- GAMMAINCCINV ----
    
    RustyLab µs per call: 125759.47 µs.
    RustyLab ms per call: 125.76 ms.
    
    SciPy (map_batches) µs per call: 404360.01 µs.
    SciPy (map_batches) ms per call: 404.36 ms.
    
    RustyLab is 3.22x quicker.
    
    ---- BETA ----
    
    RustyLab µs per call: 119411.70 µs.
    RustyLab ms per call: 119.41 ms.
    
    SciPy (map_batches) µs per call: 47770.73 µs.
    SciPy (map_batches) ms per call: 47.77 ms.
    
    RustyLab is 0.40x slower.
    
    ---- LBETA ----
    
    RustyLab µs per call: 16122.20 µs.
    RustyLab ms per call: 16.12 ms.
    
    SciPy (map_batches) µs per call: 49853.90 µs.
    SciPy (map_batches) ms per call: 49.85 ms.
    
    RustyLab is 3.09x quicker.
    
    ---- BETAINC ----
    
    RustyLab µs per call: 62392.50 µs.
    RustyLab ms per call: 62.39 ms.
    
    SciPy (map_batches) µs per call: 270500.75 µs.
    SciPy (map_batches) ms per call: 270.50 ms.
    
    RustyLab is 4.34x quicker.
    
    ---- BETAINCC ----
    
    RustyLab µs per call: 70905.59 µs.
    RustyLab ms per call: 70.91 ms.
    
    SciPy (map_batches) µs per call: 3195627.66 µs.
    SciPy (map_batches) ms per call: 3195.63 ms.
    
    RustyLab is 45.07x quicker.
    
    ---- BETAINCINV ----
    
    RustyLab µs per call: 173225.26 µs.
    RustyLab ms per call: 173.23 ms.
    
    SciPy (map_batches) µs per call: 1133413.09 µs.
    SciPy (map_batches) ms per call: 1133.41 ms.
    
    RustyLab is 6.54x quicker.
    
    ---- BETAINCCINV ----
    
    RustyLab µs per call: 175111.39 µs.
    RustyLab ms per call: 175.11 ms.
    
    SciPy (map_batches) µs per call: 1133995.64 µs.
    SciPy (map_batches) ms per call: 1134.00 ms.
    
    RustyLab is 6.48x quicker.
    
    ---- FACTORIAL ----
    
    RustyLab µs per call: 1560.49 µs.
    RustyLab ms per call: 1.56 ms.
    
    SciPy (map_batches) µs per call: 27168.42 µs.
    SciPy (map_batches) ms per call: 27.17 ms.
    
    RustyLab is 17.41x quicker.
    
    ---- LFACTORIAL ----
    
    RustyLab µs per call: 1392.30 µs.
    RustyLab ms per call: 1.39 ms.
    
    SciPy (map_batches) µs per call: 8835.96 µs.
    SciPy (map_batches) ms per call: 8.84 ms.
    
    RustyLab is 6.35x quicker.
    
    ---- ERF ----
    
    RustyLab µs per call: 9090.98 µs.
    RustyLab ms per call: 9.09 ms.
    
    SciPy (map_batches) µs per call: 13190.26 µs.
    SciPy (map_batches) ms per call: 13.19 ms.
    
    RustyLab is 1.45x quicker.
    
    ---- ERFC ----
    
    RustyLab µs per call: 9526.80 µs.
    RustyLab ms per call: 9.53 ms.
    
    SciPy (map_batches) µs per call: 13257.65 µs.
    SciPy (map_batches) ms per call: 13.26 ms.
    
    RustyLab is 1.39x quicker.
    
    ---- LOGIT ----
    
    RustyLab µs per call: 1556.91 µs.
    RustyLab ms per call: 1.56 ms.
    
    SciPy (map_batches) µs per call: 10157.10 µs.
    SciPy (map_batches) ms per call: 10.16 ms.
    
    RustyLab is 6.52x quicker.
    
    ---- EXPIT ----
    
    RustyLab µs per call: 1190.99 µs.
    RustyLab ms per call: 1.19 ms.
    
    SciPy (map_batches) µs per call: 4988.41 µs.
    SciPy (map_batches) ms per call: 4.99 ms.
    
    RustyLab is 4.19x quicker.
    
    ---- LOG_EXPIT ----
    
    RustyLab µs per call: 1933.60 µs.
    RustyLab ms per call: 1.93 ms.
    
    SciPy (map_batches) µs per call: 13542.96 µs.
    SciPy (map_batches) ms per call: 13.54 ms.
    
    RustyLab is 7.00x quicker.
    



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

    On average, RustyLab is 3.58x quicker than alternative module(s).
    RustyLab was slower in 4 out of 60 individual tests (6.7%).

