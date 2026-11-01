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
    Benchmark execution: 31 October 2026 (10:04:59) (Timezone: GMT)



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
    
    RustyLab µs per call: 1221.16 µs.
    RustyLab ms per call: 1.22 ms.
    
    SciPy function µs per call: 2268.44 µs.
    SciPy function ms per call: 2.27 ms.
    
    RustyLab is 1.86x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 502.20 µs.
    RustyLab ms per call: 0.50 ms.
    
    SciPy function µs per call: 1078.58 µs.
    SciPy function ms per call: 1.08 ms.
    
    RustyLab is 2.15x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 3121.31 µs.
    RustyLab ms per call: 3.12 ms.
    
    SciPy function µs per call: 4764.96 µs.
    SciPy function ms per call: 4.76 ms.
    
    RustyLab is 1.53x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 612.32 µs.
    RustyLab ms per call: 0.61 ms.
    
    SciPy function µs per call: 1151.77 µs.
    SciPy function ms per call: 1.15 ms.
    
    RustyLab is 1.88x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1879.89 µs.
    RustyLab ms per call: 1.88 ms.
    
    SciPy function µs per call: 6205.62 µs.
    SciPy function ms per call: 6.21 ms.
    
    RustyLab is 3.30x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 336.42 µs.
    RustyLab ms per call: 0.34 ms.
    
    SciPy function µs per call: 970.71 µs.
    SciPy function ms per call: 0.97 ms.
    
    RustyLab is 2.89x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 640.56 µs.
    RustyLab ms per call: 0.64 ms.
    
    SciPy function µs per call: 1481.90 µs.
    SciPy function ms per call: 1.48 ms.
    
    RustyLab is 2.31x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 671.13 µs.
    RustyLab ms per call: 0.67 ms.
    
    SciPy function µs per call: 1403.62 µs.
    SciPy function ms per call: 1.40 ms.
    
    RustyLab is 2.09x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 697.66 µs.
    RustyLab ms per call: 0.70 ms.
    
    SciPy function µs per call: 1305.03 µs.
    SciPy function ms per call: 1.31 ms.
    
    RustyLab is 1.87x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 384.46 µs.
    RustyLab ms per call: 0.38 ms.
    
    SciPy function µs per call: 766.69 µs.
    SciPy function ms per call: 0.77 ms.
    
    RustyLab is 1.99x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 499.99 µs.
    RustyLab ms per call: 0.50 ms.
    
    SciPy function µs per call: 605.92 µs.
    SciPy function ms per call: 0.61 ms.
    
    RustyLab is 1.21x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 2297.56 µs.
    RustyLab ms per call: 2.30 ms.
    
    SciPy function µs per call: 2298.27 µs.
    SciPy function ms per call: 2.30 ms.
    
    RustyLab is 1.00x quicker.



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
    
    RustyLab µs per call: 1.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.44 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.36x quicker.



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

