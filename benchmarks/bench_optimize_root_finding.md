```python
#-----------------------------------------------------------------------------#
# ---- NATIVE MODULES
#-----------------------------------------------------------------------------#
import math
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
    Benchmark execution: 15 December 2026 (09:45:10) (Timezone: GMT)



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
# Both libraries are given the same stopping settings, RustyLab's defaults:
# SciPy's (tol 1.48e-8, rtol 0, maxiter 50) would stop it sooner
NEWTON_SETTINGS = dict(tol=1e-12, rtol=4 * np.finfo(float).eps, maxiter=100)

rustylab_time_per_call = timeit(lambda: rl.newton(lambda x: x**3 - 1, 1.5, **NEWTON_SETTINGS), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.newton(lambda x: x**3 - 1, 1.5, **NEWTON_SETTINGS), number = RUNS)  / RUNS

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

rustylab_time_per_call = timeit(lambda: rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, **NEWTON_SETTINGS), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, **NEWTON_SETTINGS), number = RUNS)  / RUNS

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

rustylab_time_per_call = timeit(lambda: rl.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x, **NEWTON_SETTINGS), number = RUNS)  / RUNS
alt_func_time_per_call = timeit(lambda: sc.newton(lambda x: x**3 - 1, 1.5, fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x, **NEWTON_SETTINGS), number = RUNS)  / RUNS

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
    
    RustyLab µs per call: 1.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 69.38 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 58.35x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.56 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 53.74 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 34.42x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.46 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 37.15 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 25.48x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - COMPLEX X0
#-----------------------------------------------------------------------------#
RUNS = 100
# Both libraries are given the same stopping settings, RustyLab's defaults:
# SciPy's (tol 1.48e-8, rtol 0, maxiter 50) would stop it sooner
NEWTON_SETTINGS = dict(tol=1e-12, rtol=4 * np.finfo(float).eps, maxiter=100)

cases = {
    "secant":         dict(),
    "newton-raphson": dict(fprime=lambda z: 2 * z),
    "halley":         dict(fprime=lambda z: 2 * z, fprime2=lambda z: 2),
}
for label, kwargs in cases.items():
    rustylab_time_per_call = timeit(lambda: rl.newton(lambda z: z**2 + 1, 0.5 + 0.5j, **kwargs, **NEWTON_SETTINGS), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc.newton(lambda z: z**2 + 1, 0.5 + 0.5j, **kwargs, **NEWTON_SETTINGS), number = RUNS) / RUNS

    print(f"---- NEWTON ({label}, complex x0) ----")
    print(f"Number of runs: {RUNS}.")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- NEWTON (secant, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.47 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 82.60 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 56.37x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.83 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 63.49 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 34.78x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.00 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 54.48 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 27.28x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - ARRAY X0
#-----------------------------------------------------------------------------#
# 1,000 elements stay below ROOT_PAR_MIN_ELEMS, 1 million run on the crate pool.
# Both libraries are given the same stopping settings, RustyLab's defaults:
# SciPy's (tol 1.48e-8, rtol 0, maxiter 50) would stop it sooner
NEWTON_SETTINGS = dict(tol=1e-12, rtol=4 * np.finfo(float).eps, maxiter=100)

problems = {
    "real":    (lambda x, a: x**3 - a, lambda x, a: 3 * x**2, lambda x, a: 6 * x, 1.5),
    "complex": (lambda z, a: z**2 + a, lambda z, a: 2 * z, lambda z, a: np.full_like(z, 2), 0.5 + 1.0j),
}
for kind, (f, fprime, fprime2, start) in problems.items():
    for n, RUNS in ((1_000, 100), (1_000_000, 20)):
        a = np.linspace(0.5, 2.0, n)
        x0 = np.full(n, start)

        cases = {
            "secant":         dict(),
            "newton-raphson": dict(fprime=fprime),
            "halley":         dict(fprime=fprime, fprime2=fprime2),
        }
        for label, kwargs in cases.items():
            # Hoisted out of the timing as a correctness check, and warms both functions before the first run
            assert np.allclose(rl.newton(f, x0, args=(a,), **kwargs, **NEWTON_SETTINGS), sc.newton(f, x0, args=(a,), **kwargs, **NEWTON_SETTINGS))

            rustylab_time_per_call = timeit(lambda: rl.newton(f, x0, args=(a,), **kwargs, **NEWTON_SETTINGS), number = RUNS) / RUNS
            alt_func_time_per_call = timeit(lambda: sc.newton(f, x0, args=(a,), **kwargs, **NEWTON_SETTINGS), number = RUNS) / RUNS

            print(f"---- NEWTON ({label}, {kind} x0) ----")
            print(f"Number of runs: {RUNS}. Elements per call: {n:,}.")

            print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
            print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

            print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
            print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

            ratio = alt_func_time_per_call / rustylab_time_per_call
            benchmark_results.append(ratio)
            print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- NEWTON (secant, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 81.24 µs.
    RustyLab ms per call: 0.08 ms.
    
    SciPy function µs per call: 185.61 µs.
    SciPy function ms per call: 0.19 ms.
    
    RustyLab is 2.28x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 68.51 µs.
    RustyLab ms per call: 0.07 ms.
    
    SciPy function µs per call: 131.20 µs.
    SciPy function ms per call: 0.13 ms.
    
    RustyLab is 1.92x quicker.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 67.74 µs.
    RustyLab ms per call: 0.07 ms.
    
    SciPy function µs per call: 120.22 µs.
    SciPy function ms per call: 0.12 ms.
    
    RustyLab is 1.77x quicker.
    
    ---- NEWTON (secant, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 59086.82 µs.
    RustyLab ms per call: 59.09 ms.
    
    SciPy function µs per call: 121315.84 µs.
    SciPy function ms per call: 121.32 ms.
    
    RustyLab is 2.05x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 56098.98 µs.
    RustyLab ms per call: 56.10 ms.
    
    SciPy function µs per call: 69319.36 µs.
    SciPy function ms per call: 69.32 ms.
    
    RustyLab is 1.24x quicker.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 51016.13 µs.
    RustyLab ms per call: 51.02 ms.
    
    SciPy function µs per call: 73850.57 µs.
    SciPy function ms per call: 73.85 ms.
    
    RustyLab is 1.45x quicker.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 114.21 µs.
    RustyLab ms per call: 0.11 ms.
    
    SciPy function µs per call: 160.34 µs.
    SciPy function ms per call: 0.16 ms.
    
    RustyLab is 1.40x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 87.06 µs.
    RustyLab ms per call: 0.09 ms.
    
    SciPy function µs per call: 101.06 µs.
    SciPy function ms per call: 0.10 ms.
    
    RustyLab is 1.16x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 109.86 µs.
    RustyLab ms per call: 0.11 ms.
    
    SciPy function µs per call: 110.66 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 1.01x quicker.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 98534.43 µs.
    RustyLab ms per call: 98.53 ms.
    
    SciPy function µs per call: 180080.36 µs.
    SciPy function ms per call: 180.08 ms.
    
    RustyLab is 1.83x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 94821.72 µs.
    RustyLab ms per call: 94.82 ms.
    
    SciPy function µs per call: 110080.72 µs.
    SciPy function ms per call: 110.08 ms.
    
    RustyLab is 1.16x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 90196.50 µs.
    RustyLab ms per call: 90.20 ms.
    
    SciPy function µs per call: 119954.66 µs.
    SciPy function ms per call: 119.95 ms.
    
    RustyLab is 1.33x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION FIXED_POINT - SCALAR X0
#-----------------------------------------------------------------------------#
# Both are given the same settings: rustylab's default xtol (1e-12) is tighter
# than SciPy's (1e-8), and would make it do more iterations
RUNS = 100
XTOL, MAXITER = 1e-8, 500

problems = {
    "real":    (math.cos, 1.0),
    "complex": (lambda z: 0.5 * (z + 1j / z), 1 + 0j),
}
for kind, (g, x0) in problems.items():
    for method in ("del2", "iteration"):
        # Hoisted out of the timing as a correctness check, and warms both functions before the first run
        assert np.isclose(rl.fixed_point(g, x0, xtol=XTOL, maxiter=MAXITER, method=method), sc.fixed_point(g, x0, xtol=XTOL, maxiter=MAXITER, method=method))

        rustylab_time_per_call = timeit(lambda: rl.fixed_point(g, x0, xtol=XTOL, maxiter=MAXITER, method=method), number = RUNS) / RUNS
        alt_func_time_per_call = timeit(lambda: sc.fixed_point(g, x0, xtol=XTOL, maxiter=MAXITER, method=method), number = RUNS) / RUNS

        print(f"---- FIXED_POINT ({method}, {kind} x0) ----")
        print(f"Number of runs: {RUNS}.")

        print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
        print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

        print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
        print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

        ratio = alt_func_time_per_call / rustylab_time_per_call
        benchmark_results.append(ratio)
        print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- FIXED_POINT (del2, real x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 0.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 95.70 µs.
    SciPy function ms per call: 0.10 ms.
    
    RustyLab is 201.01x quicker.
    
    ---- FIXED_POINT (iteration, real x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 562.05 µs.
    SciPy function ms per call: 0.56 ms.
    
    RustyLab is 243.69x quicker.
    
    ---- FIXED_POINT (del2, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 131.59 µs.
    SciPy function ms per call: 0.13 ms.
    
    RustyLab is 120.67x quicker.
    
    ---- FIXED_POINT (iteration, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 89.69 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 75.46x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION FIXED_POINT - ARRAY X0
#-----------------------------------------------------------------------------#
# Same sizes as the newton array cell, for comparability. Each element has its
# own fixed point, (1 + sqrt(1 + 4a)) / 2.
f = lambda x, a: np.sqrt(x + a)
XTOL, MAXITER = 1e-8, 500   # the same settings for both, as in the scalar cell

for n, RUNS in ((1_000, 100), (1_000_000, 20)):
    a = np.linspace(0.5, 2.0, n)
    x0 = np.zeros(n)

    for method in ("del2", "iteration"):
        # Hoisted out of the timing as a correctness check, and warms both functions before the first run
        assert np.allclose(rl.fixed_point(f, x0, args=(a,), xtol=XTOL, maxiter=MAXITER, method=method), sc.fixed_point(f, x0, args=(a,), xtol=XTOL, maxiter=MAXITER, method=method))

        rustylab_time_per_call = timeit(lambda: rl.fixed_point(f, x0, args=(a,), xtol=XTOL, maxiter=MAXITER, method=method), number = RUNS) / RUNS
        alt_func_time_per_call = timeit(lambda: sc.fixed_point(f, x0, args=(a,), xtol=XTOL, maxiter=MAXITER, method=method), number = RUNS) / RUNS

        print(f"---- FIXED_POINT ({method}, real x0) ----")
        print(f"Number of runs: {RUNS}. Elements per call: {n:,}.")

        print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
        print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

        print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
        print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

        ratio = alt_func_time_per_call / rustylab_time_per_call
        benchmark_results.append(ratio)
        print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- FIXED_POINT (del2, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 47.71 µs.
    RustyLab ms per call: 0.05 ms.
    
    SciPy function µs per call: 171.97 µs.
    SciPy function ms per call: 0.17 ms.
    
    RustyLab is 3.60x quicker.
    
    ---- FIXED_POINT (iteration, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 88.94 µs.
    RustyLab ms per call: 0.09 ms.
    
    SciPy function µs per call: 354.19 µs.
    SciPy function ms per call: 0.35 ms.
    
    RustyLab is 3.98x quicker.
    
    ---- FIXED_POINT (del2, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 46263.38 µs.
    RustyLab ms per call: 46.26 ms.
    
    SciPy function µs per call: 109947.99 µs.
    SciPy function ms per call: 109.95 ms.
    
    RustyLab is 2.38x quicker.
    
    ---- FIXED_POINT (iteration, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 78937.33 µs.
    RustyLab ms per call: 78.94 ms.
    
    SciPy function µs per call: 173006.71 µs.
    SciPy function ms per call: 173.01 ms.
    
    RustyLab is 2.19x quicker.
    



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
    
    RustyLab µs per call: 3.61 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.47 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 8.44x quicker.
    
    ---- BRENTQ ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.65 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.53 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 5.16x quicker.
    
    ---- BRENTH ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.38 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 6.94x quicker.
    
    ---- RIDDER ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.51 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.91x quicker.
    
    ---- TOMS748 ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 277.94 µs.
    SciPy function ms per call: 0.28 ms.
    
    RustyLab is 257.56x quicker.
    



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
    
    RustyLab µs per call: 1.45 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 12.89 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 8.88x quicker.
    
    ---- ROOT_SCALAR (x0, newton, fprime=True) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.59 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 61.27 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 38.62x quicker.
    
    ---- ROOT_SCALAR (x0, newton, no derivative) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.45 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 240.14 µs.
    SciPy function ms per call: 0.24 ms.
    
    RustyLab is 165.29x quicker.
    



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

    On average, RustyLab is 9.11x quicker than alternative module(s).
    RustyLab was slower in 0 out of 34 individual tests (0.0%).

