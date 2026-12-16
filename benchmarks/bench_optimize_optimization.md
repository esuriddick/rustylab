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
import rustylab.optimize as rl
import scipy
import scipy.optimize as sc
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
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 15 December 2026 (09:43:35) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- TEST PROBLEMS
#-----------------------------------------------------------------------------#
# SciPy's Rosenbrock function and its derivatives are passed to both libraries,
# so the Python callbacks are identical and only the solver itself differs.
X0 = [1.3, 0.7, 0.8]
X0_BOUNDED = [0.3, 0.3]
BOUNDS = [(0.0, 0.5), (0.0, 0.5)]
X0_LARGE = np.full(100, 0.5)
```


```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - NELDER-MEAD
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "Nelder-Mead"), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "Nelder-Mead"), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - NELDER-MEAD (BOUNDED)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0_BOUNDED, method = "Nelder-Mead", bounds = BOUNDS), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0_BOUNDED, method = "Nelder-Mead", bounds = BOUNDS), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - POWELL
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "Powell"), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "Powell"), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - POWELL (BOUNDED)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0_BOUNDED, method = "Powell", bounds = BOUNDS), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0_BOUNDED, method = "Powell", bounds = BOUNDS), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - BFGS (FINITE DIFFERENCES)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "BFGS"), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "BFGS"), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - BFGS (ANALYTIC GRADIENT)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "BFGS", jac = sc.rosen_der), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "BFGS", jac = sc.rosen_der), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - CG (ANALYTIC GRADIENT)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "CG", jac = sc.rosen_der), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "CG", jac = sc.rosen_der), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - NEWTON-CG (HESSIAN)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "Newton-CG", jac = sc.rosen_der, hess = sc.rosen_hess), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "Newton-CG", jac = sc.rosen_der, hess = sc.rosen_hess), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - NEWTON-CG (HESSIAN-VECTOR PRODUCT)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "Newton-CG", jac = sc.rosen_der, hessp = sc.rosen_hess_prod), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "Newton-CG", jac = sc.rosen_der, hessp = sc.rosen_hess_prod), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - L-BFGS-B (ANALYTIC GRADIENT)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0, method = "L-BFGS-B", jac = sc.rosen_der), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0, method = "L-BFGS-B", jac = sc.rosen_der), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - L-BFGS-B (BOUNDED)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, [0.5, 0.5, 0.5], method = "L-BFGS-B", jac = sc.rosen_der, bounds = [(0.0, 0.8)] * 3), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, [0.5, 0.5, 0.5], method = "L-BFGS-B", jac = sc.rosen_der, bounds = [(0.0, 0.8)] * 3), number = RUNS)  / RUNS

print(f"Number of runs: {RUNS}.")

print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

ratio = alt_func_time_per_call / rustylab_time_per_call
benchmark_results.append(ratio)
print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.")

#-----------------------------------------------------------------------------#
# ---- FUNCTION MINIMIZE - L-BFGS-B (100 VARIABLES)
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, X0_LARGE, method = "L-BFGS-B", jac = sc.rosen_der), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, X0_LARGE, method = "L-BFGS-B", jac = sc.rosen_der), number = RUNS)  / RUNS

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
    
    RustyLab µs per call: 1217.29 µs.
    RustyLab ms per call: 1.22 ms.
    
    SciPy function µs per call: 2233.43 µs.
    SciPy function ms per call: 2.23 ms.
    
    RustyLab is 1.83x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 466.91 µs.
    RustyLab ms per call: 0.47 ms.
    
    SciPy function µs per call: 1047.74 µs.
    SciPy function ms per call: 1.05 ms.
    
    RustyLab is 2.24x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 3030.02 µs.
    RustyLab ms per call: 3.03 ms.
    
    SciPy function µs per call: 4668.40 µs.
    SciPy function ms per call: 4.67 ms.
    
    RustyLab is 1.54x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 616.40 µs.
    RustyLab ms per call: 0.62 ms.
    
    SciPy function µs per call: 1124.97 µs.
    SciPy function ms per call: 1.12 ms.
    
    RustyLab is 1.83x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1860.16 µs.
    RustyLab ms per call: 1.86 ms.
    
    SciPy function µs per call: 5545.48 µs.
    SciPy function ms per call: 5.55 ms.
    
    RustyLab is 2.98x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 309.31 µs.
    RustyLab ms per call: 0.31 ms.
    
    SciPy function µs per call: 835.21 µs.
    SciPy function ms per call: 0.84 ms.
    
    RustyLab is 2.70x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 628.58 µs.
    RustyLab ms per call: 0.63 ms.
    
    SciPy function µs per call: 1385.26 µs.
    SciPy function ms per call: 1.39 ms.
    
    RustyLab is 2.20x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 645.42 µs.
    RustyLab ms per call: 0.65 ms.
    
    SciPy function µs per call: 1306.33 µs.
    SciPy function ms per call: 1.31 ms.
    
    RustyLab is 2.02x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 677.09 µs.
    RustyLab ms per call: 0.68 ms.
    
    SciPy function µs per call: 1225.98 µs.
    SciPy function ms per call: 1.23 ms.
    
    RustyLab is 1.81x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 369.34 µs.
    RustyLab ms per call: 0.37 ms.
    
    SciPy function µs per call: 738.25 µs.
    SciPy function ms per call: 0.74 ms.
    
    RustyLab is 2.00x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 513.36 µs.
    RustyLab ms per call: 0.51 ms.
    
    SciPy function µs per call: 629.27 µs.
    SciPy function ms per call: 0.63 ms.
    
    RustyLab is 1.23x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 2224.67 µs.
    RustyLab ms per call: 2.22 ms.
    
    SciPy function µs per call: 2747.43 µs.
    SciPy function ms per call: 2.75 ms.
    
    RustyLab is 1.23x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- CLASS BOUNDS
#-----------------------------------------------------------------------------#
RUNS = 100

rustylab_time_per_call = timeit(lambda: rl.Bounds([0.0] * 3, [0.8] * 3), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.Bounds([0.0] * 3, [0.8] * 3), number = RUNS)  / RUNS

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
    
    RustyLab µs per call: 1.05 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.10 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.72x quicker.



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

    On average, RustyLab is 2.12x quicker than alternative module(s).
    RustyLab was slower in 0 out of 13 individual tests (0.0%).

