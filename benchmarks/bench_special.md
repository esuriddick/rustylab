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
    Benchmark execution: 19 September 2026 (11:56:59) (Timezone: GMT)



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
    
    RustyLab µs per call: 0.16 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.88 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 5.66x quicker.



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
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.80 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 6.98x quicker.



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
    
    SciPy function µs per call: 0.85 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 7.90x quicker.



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
    
    SciPy function µs per call: 0.89 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.44x quicker.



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
    
    SciPy function µs per call: 0.81 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.27x quicker.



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
    
    RustyLab µs per call: 0.99 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.14 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.16x quicker.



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
    
    RustyLab µs per call: 0.94 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.97 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.04x quicker.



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
    
    SciPy function µs per call: 0.93 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 6.69x quicker.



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
    
    SciPy function µs per call: 1.36 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 6.23x quicker.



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
    
    RustyLab µs per call: 0.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.28 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.52x quicker.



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
    
    RustyLab µs per call: 0.32 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.02 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 6.41x quicker.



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
    
    RustyLab µs per call: 1.86 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.24 µs.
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
    
    RustyLab µs per call: 0.76 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.65 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.17x quicker.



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
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 5.75 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 47.43x quicker.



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
    
    SciPy function µs per call: 0.86 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 7.05x quicker.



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
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.80 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.44x quicker.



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
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.05 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.55x quicker.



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
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.25 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.67x quicker.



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
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.19 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.81x quicker.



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
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.28 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.83x quicker.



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

    On average, RustyLab is 6.02x quicker than alternative module(s).
    RustyLab was slower in 0 out of 20 individual tests (0.0%).

