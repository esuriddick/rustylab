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
    Benchmark execution: 11 October 2026 (22:43:27) (Timezone: GMT)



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
    
    RustyLab µs per call: 1163.11 µs.
    RustyLab ms per call: 1.16 ms.
    
    SciPy function µs per call: 2176.30 µs.
    SciPy function ms per call: 2.18 ms.
    
    RustyLab is 1.87x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 444.45 µs.
    RustyLab ms per call: 0.44 ms.
    
    SciPy function µs per call: 1033.03 µs.
    SciPy function ms per call: 1.03 ms.
    
    RustyLab is 2.32x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 2981.95 µs.
    RustyLab ms per call: 2.98 ms.
    
    SciPy function µs per call: 4669.72 µs.
    SciPy function ms per call: 4.67 ms.
    
    RustyLab is 1.57x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 578.26 µs.
    RustyLab ms per call: 0.58 ms.
    
    SciPy function µs per call: 1108.63 µs.
    SciPy function ms per call: 1.11 ms.
    
    RustyLab is 1.92x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1803.34 µs.
    RustyLab ms per call: 1.80 ms.
    
    SciPy function µs per call: 5513.55 µs.
    SciPy function ms per call: 5.51 ms.
    
    RustyLab is 3.06x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 309.01 µs.
    RustyLab ms per call: 0.31 ms.
    
    SciPy function µs per call: 832.40 µs.
    SciPy function ms per call: 0.83 ms.
    
    RustyLab is 2.69x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 622.91 µs.
    RustyLab ms per call: 0.62 ms.
    
    SciPy function µs per call: 1393.70 µs.
    SciPy function ms per call: 1.39 ms.
    
    RustyLab is 2.24x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 637.78 µs.
    RustyLab ms per call: 0.64 ms.
    
    SciPy function µs per call: 1331.21 µs.
    SciPy function ms per call: 1.33 ms.
    
    RustyLab is 2.09x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 720.97 µs.
    RustyLab ms per call: 0.72 ms.
    
    SciPy function µs per call: 1269.92 µs.
    SciPy function ms per call: 1.27 ms.
    
    RustyLab is 1.76x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 354.90 µs.
    RustyLab ms per call: 0.35 ms.
    
    SciPy function µs per call: 570.24 µs.
    SciPy function ms per call: 0.57 ms.
    
    RustyLab is 1.61x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 366.34 µs.
    RustyLab ms per call: 0.37 ms.
    
    SciPy function µs per call: 467.09 µs.
    SciPy function ms per call: 0.47 ms.
    
    RustyLab is 1.28x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 2124.17 µs.
    RustyLab ms per call: 2.12 ms.
    
    SciPy function µs per call: 2148.55 µs.
    SciPy function ms per call: 2.15 ms.
    
    RustyLab is 1.01x quicker.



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
    
    RustyLab µs per call: 1.42 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.14 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 5.74x quicker.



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

    On average, RustyLab is 2.24x quicker than alternative module(s).
    RustyLab was slower in 0 out of 13 individual tests (0.0%).

