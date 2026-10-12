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
import rustylab.optimize as rl
import scipy.optimize as sc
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
    Benchmark execution: 12 October 2026 (23:11:09) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - SECANT METHOD
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.newton(lambda x: x**3 - 1, 1.5), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.newton(lambda x: x**3 - 1, 1.5), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - NEWTON-RAPHSON METHOD
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - HALLEY'S METHOD
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x), number = RUNS)  / RUNS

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
    
    RustyLab µs per call: 0.96 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 65.17 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 67.57x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 51.66 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 41.86x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.18 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 36.31 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 30.65x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTIONS BISECT, BRENTQ, BRENTH, RIDDER, TOMS748
#-----------------------------------------------------------------------------#
RUNS = 100

for name in ("bisect", "brentq", "brenth", "ridder", "toms748"):
    rl_func, sc_func = getattr(rl, name), getattr(sc, name)
    rustylab_time_per_call = timeit(lambda: rl_func(lambda x: x**3 - 1, 0.5, 2.0), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc_func(lambda x: x**3 - 1, 0.5, 2.0), number = RUNS) / RUNS

    print(f"---- {name.upper()} ----")
    print(f"Number of runs: {RUNS}.")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- BISECT ----
    Number of runs: 100.
    
    RustyLab µs per call: 3.66 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.78 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 7.87x quicker.
    
    ---- BRENTQ ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.04 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.14 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.79x quicker.
    
    ---- BRENTH ----
    Number of runs: 100.
    
    RustyLab µs per call: 0.99 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 7.87 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.98x quicker.
    
    ---- RIDDER ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 9.94 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.70x quicker.
    
    ---- TOMS748 ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 266.94 µs.
    SciPy function ms per call: 0.27 ms.
    
    RustyLab is 247.44x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION ROOT_SCALAR
#-----------------------------------------------------------------------------#
RUNS = 100

def f_and_fprime(x):
    return x**3 - 1, 3 * x**2

cases = {
    "bracket, brentq":           dict(f=lambda x: x**3 - 1, bracket=[0.5, 2.0], method="brentq"),
    "x0, newton, fprime=True":   dict(f=f_and_fprime, x0=1.5, fprime=True, method="newton"),
    "x0, newton, no derivative": dict(f=lambda x: x**3 - 1, x0=1.5, method="newton"),
}
for label, kwargs in cases.items():
    rustylab_time_per_call = timeit(lambda: rl.root_scalar(**kwargs), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc.root_scalar(**kwargs), number = RUNS) / RUNS

    print(f"---- ROOT_SCALAR ({label}) ----")
    print(f"Number of runs: {RUNS}.")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- ROOT_SCALAR (bracket, brentq) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.70 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 13.15 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.72x quicker.
    
    ---- ROOT_SCALAR (x0, newton, fprime=True) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.45 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.98 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 40.70x quicker.
    
    ---- ROOT_SCALAR (x0, newton, no derivative) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.84 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 233.54 µs.
    SciPy function ms per call: 0.23 ms.
    
    RustyLab is 126.75x quicker.
    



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

    On average, RustyLab is 54.00x quicker than alternative module(s).
    RustyLab was slower in 0 out of 11 individual tests (0.0%).

