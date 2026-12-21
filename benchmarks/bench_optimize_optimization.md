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
    NumPy version: 2.5.5
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 21 December 2026 (14:50:33) (Timezone: GMT)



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
# ---- FUNCTION MINIMIZE
#-----------------------------------------------------------------------------#
# label: (starting point, keyword arguments)
MINIMIZE_CASES = {
    "Nelder-Mead":                         (X0,              dict(method = "Nelder-Mead")),
    "Nelder-Mead (bounded)":               (X0_BOUNDED,      dict(method = "Nelder-Mead", bounds = BOUNDS)),
    "Powell":                              (X0,              dict(method = "Powell")),
    "Powell (bounded)":                    (X0_BOUNDED,      dict(method = "Powell", bounds = BOUNDS)),
    "BFGS (finite differences)":           (X0,              dict(method = "BFGS")),
    "BFGS (analytic gradient)":            (X0,              dict(method = "BFGS", jac = sc.rosen_der)),
    "CG (analytic gradient)":              (X0,              dict(method = "CG", jac = sc.rosen_der)),
    "Newton-CG (Hessian)":                 (X0,              dict(method = "Newton-CG", jac = sc.rosen_der, hess = sc.rosen_hess)),
    "Newton-CG (Hessian-vector product)":  (X0,              dict(method = "Newton-CG", jac = sc.rosen_der, hessp = sc.rosen_hess_prod)),
    "L-BFGS-B (analytic gradient)":        (X0,              dict(method = "L-BFGS-B", jac = sc.rosen_der)),
    "L-BFGS-B (bounded)":                  ([0.5, 0.5, 0.5], dict(method = "L-BFGS-B", jac = sc.rosen_der, bounds = [(0.0, 0.8)] * 3)),
    "L-BFGS-B (100 variables)":            (X0_LARGE,        dict(method = "L-BFGS-B", jac = sc.rosen_der)),
}

RUNS = 100
print(f"Number of runs: {RUNS}.")

for label, (x0, kwargs) in MINIMIZE_CASES.items():
    # Doubles as a correctness check, and warms both functions before the first run.
    rl_result, sc_result = rl.minimize(sc.rosen, x0, **kwargs), sc.minimize(sc.rosen, x0, **kwargs)
    assert np.allclose(rl_result.fun, sc_result.fun, rtol = 1e-6, atol = 1e-8), (label, rl_result.fun, sc_result.fun)

    rustylab_time_per_call = timeit(lambda: rl.minimize(sc.rosen, x0, **kwargs), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc.minimize(sc.rosen, x0, **kwargs), number = RUNS) / RUNS

    print(f"---- MINIMIZE - {label.upper()} ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 100.
    ---- MINIMIZE - NELDER-MEAD ----
    
    RustyLab µs per call: 1181.00 µs.
    RustyLab ms per call: 1.18 ms.
    
    SciPy function µs per call: 2195.45 µs.
    SciPy function ms per call: 2.20 ms.
    
    RustyLab is 1.86x quicker.
    
    ---- MINIMIZE - NELDER-MEAD (BOUNDED) ----
    
    RustyLab µs per call: 458.60 µs.
    RustyLab ms per call: 0.46 ms.
    
    SciPy function µs per call: 997.18 µs.
    SciPy function ms per call: 1.00 ms.
    
    RustyLab is 2.17x quicker.
    
    ---- MINIMIZE - POWELL ----
    
    RustyLab µs per call: 3053.45 µs.
    RustyLab ms per call: 3.05 ms.
    
    SciPy function µs per call: 4647.54 µs.
    SciPy function ms per call: 4.65 ms.
    
    RustyLab is 1.52x quicker.
    
    ---- MINIMIZE - POWELL (BOUNDED) ----
    
    RustyLab µs per call: 596.29 µs.
    RustyLab ms per call: 0.60 ms.
    
    SciPy function µs per call: 1106.23 µs.
    SciPy function ms per call: 1.11 ms.
    
    RustyLab is 1.86x quicker.
    
    ---- MINIMIZE - BFGS (FINITE DIFFERENCES) ----
    
    RustyLab µs per call: 1851.93 µs.
    RustyLab ms per call: 1.85 ms.
    
    SciPy function µs per call: 5450.20 µs.
    SciPy function ms per call: 5.45 ms.
    
    RustyLab is 2.94x quicker.
    
    ---- MINIMIZE - BFGS (ANALYTIC GRADIENT) ----
    
    RustyLab µs per call: 310.67 µs.
    RustyLab ms per call: 0.31 ms.
    
    SciPy function µs per call: 840.34 µs.
    SciPy function ms per call: 0.84 ms.
    
    RustyLab is 2.70x quicker.
    
    ---- MINIMIZE - CG (ANALYTIC GRADIENT) ----
    
    RustyLab µs per call: 641.96 µs.
    RustyLab ms per call: 0.64 ms.
    
    SciPy function µs per call: 1426.19 µs.
    SciPy function ms per call: 1.43 ms.
    
    RustyLab is 2.22x quicker.
    
    ---- MINIMIZE - NEWTON-CG (HESSIAN) ----
    
    RustyLab µs per call: 663.03 µs.
    RustyLab ms per call: 0.66 ms.
    
    SciPy function µs per call: 1314.16 µs.
    SciPy function ms per call: 1.31 ms.
    
    RustyLab is 1.98x quicker.
    
    ---- MINIMIZE - NEWTON-CG (HESSIAN-VECTOR PRODUCT) ----
    
    RustyLab µs per call: 671.16 µs.
    RustyLab ms per call: 0.67 ms.
    
    SciPy function µs per call: 1229.87 µs.
    SciPy function ms per call: 1.23 ms.
    
    RustyLab is 1.83x quicker.
    
    ---- MINIMIZE - L-BFGS-B (ANALYTIC GRADIENT) ----
    
    RustyLab µs per call: 504.32 µs.
    RustyLab ms per call: 0.50 ms.
    
    SciPy function µs per call: 771.15 µs.
    SciPy function ms per call: 0.77 ms.
    
    RustyLab is 1.53x quicker.
    
    ---- MINIMIZE - L-BFGS-B (BOUNDED) ----
    
    RustyLab µs per call: 489.03 µs.
    RustyLab ms per call: 0.49 ms.
    
    SciPy function µs per call: 593.31 µs.
    SciPy function ms per call: 0.59 ms.
    
    RustyLab is 1.21x quicker.
    
    ---- MINIMIZE - L-BFGS-B (100 VARIABLES) ----
    
    RustyLab µs per call: 2210.81 µs.
    RustyLab ms per call: 2.21 ms.
    
    SciPy function µs per call: 2745.63 µs.
    SciPy function ms per call: 2.75 ms.
    
    RustyLab is 1.24x quicker.
    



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
    
    RustyLab µs per call: 1.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.76 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 8.00x quicker.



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

    On average, RustyLab is 2.08x quicker than alternative module(s).
    RustyLab was slower in 0 out of 13 individual tests (0.0%).

