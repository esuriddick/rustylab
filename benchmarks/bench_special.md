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
import rustylab.special as rl
import scipy.special as sc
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
    Benchmark execution: 25 May 2026 (09:56:46) (Timezone: GMT)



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
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.86 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 4.59x quicker.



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
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.76 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 4.06x quicker.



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
    
    RustyLab µs per call: 0.51 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.78 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.53x quicker.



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
    
    RustyLab µs per call: 0.54 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.77 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.42x quicker.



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
    
    RustyLab µs per call: 0.55 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.00 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.81x quicker.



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
    
    RustyLab µs per call: 0.40 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.98 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.44x quicker.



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
    
    RustyLab µs per call: 0.85 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.22 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.44x quicker.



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
    
    RustyLab µs per call: 0.95 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.14 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.24x quicker.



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
    
    RustyLab µs per call: 0.18 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 6.26 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 34.69x quicker.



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
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.87 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 5.28x quicker.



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
    
    RustyLab µs per call: 0.47 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.23 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.65x quicker.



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
    
    RustyLab µs per call: 0.43 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.14 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.65x quicker.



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

    On average, RustyLab is 5.40x quicker than alternative module(s).

