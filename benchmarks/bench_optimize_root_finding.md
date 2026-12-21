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
    NumPy version: 2.5.5
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 21 December 2026 (14:52:09) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - SCALAR X0
#-----------------------------------------------------------------------------#
RUNS = 100
# Both libraries are given the same stopping settings, RustyLab's defaults:
# SciPy's (tol 1.48e-8, rtol 0, maxiter 50) would stop it sooner
NEWTON_SETTINGS = dict(tol=1e-12, rtol=4 * np.finfo(float).eps, maxiter=100)

cases = {
    "secant":         dict(),
    "newton-raphson": dict(fprime=lambda x: 3 * x**2),
    "halley":         dict(fprime=lambda x: 3 * x**2, fprime2=lambda x: 6 * x),
}
for label, kwargs in cases.items():
    # Hoisted out of the timing as a correctness check, and warms both functions before the first run
    assert np.isclose(rl.newton(lambda x: x**3 - 1, 1.5, **kwargs, **NEWTON_SETTINGS), sc.newton(lambda x: x**3 - 1, 1.5, **kwargs, **NEWTON_SETTINGS)), label

    rustylab_time_per_call = timeit(lambda: rl.newton(lambda x: x**3 - 1, 1.5, **kwargs, **NEWTON_SETTINGS), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc.newton(lambda x: x**3 - 1, 1.5, **kwargs, **NEWTON_SETTINGS), number = RUNS) / RUNS

    print(f"---- NEWTON ({label}, real x0) ----")
    print(f"Number of runs: {RUNS}.")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    ---- NEWTON (secant, real x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 86.96 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 80.73x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.42 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 67.90 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 28.08x quicker.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.30 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 38.36 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 29.46x quicker.
    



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
    
    RustyLab µs per call: 1.65 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 77.37 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 46.83x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.84 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 65.10 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 35.33x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.86 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 50.17 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 27.02x quicker.
    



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
    
    RustyLab µs per call: 84.49 µs.
    RustyLab ms per call: 0.08 ms.
    
    SciPy function µs per call: 172.66 µs.
    SciPy function ms per call: 0.17 ms.
    
    RustyLab is 2.04x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 70.19 µs.
    RustyLab ms per call: 0.07 ms.
    
    SciPy function µs per call: 109.31 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 1.56x quicker.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 66.47 µs.
    RustyLab ms per call: 0.07 ms.
    
    SciPy function µs per call: 110.63 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 1.66x quicker.
    
    ---- NEWTON (secant, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 59568.01 µs.
    RustyLab ms per call: 59.57 ms.
    
    SciPy function µs per call: 115235.64 µs.
    SciPy function ms per call: 115.24 ms.
    
    RustyLab is 1.93x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 54802.53 µs.
    RustyLab ms per call: 54.80 ms.
    
    SciPy function µs per call: 69582.43 µs.
    SciPy function ms per call: 69.58 ms.
    
    RustyLab is 1.27x quicker.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 50329.83 µs.
    RustyLab ms per call: 50.33 ms.
    
    SciPy function µs per call: 70608.98 µs.
    SciPy function ms per call: 70.61 ms.
    
    RustyLab is 1.40x quicker.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 115.79 µs.
    RustyLab ms per call: 0.12 ms.
    
    SciPy function µs per call: 159.26 µs.
    SciPy function ms per call: 0.16 ms.
    
    RustyLab is 1.38x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 87.78 µs.
    RustyLab ms per call: 0.09 ms.
    
    SciPy function µs per call: 101.01 µs.
    SciPy function ms per call: 0.10 ms.
    
    RustyLab is 1.15x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 114.03 µs.
    RustyLab ms per call: 0.11 ms.
    
    SciPy function µs per call: 109.99 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 0.96x slower.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 101224.73 µs.
    RustyLab ms per call: 101.22 ms.
    
    SciPy function µs per call: 177108.94 µs.
    SciPy function ms per call: 177.11 ms.
    
    RustyLab is 1.75x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 94462.84 µs.
    RustyLab ms per call: 94.46 ms.
    
    SciPy function µs per call: 110115.07 µs.
    SciPy function ms per call: 110.12 ms.
    
    RustyLab is 1.17x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 89005.59 µs.
    RustyLab ms per call: 89.01 ms.
    
    SciPy function µs per call: 116848.30 µs.
    SciPy function ms per call: 116.85 ms.
    
    RustyLab is 1.31x quicker.
    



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
    
    RustyLab µs per call: 0.47 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 97.24 µs.
    SciPy function ms per call: 0.10 ms.
    
    RustyLab is 206.64x quicker.
    
    ---- FIXED_POINT (iteration, real x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.02 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 582.48 µs.
    SciPy function ms per call: 0.58 ms.
    
    RustyLab is 288.98x quicker.
    
    ---- FIXED_POINT (del2, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 122.98 µs.
    SciPy function ms per call: 0.12 ms.
    
    RustyLab is 103.32x quicker.
    
    ---- FIXED_POINT (iteration, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 89.34 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 81.16x quicker.
    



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
    
    RustyLab µs per call: 48.03 µs.
    RustyLab ms per call: 0.05 ms.
    
    SciPy function µs per call: 197.79 µs.
    SciPy function ms per call: 0.20 ms.
    
    RustyLab is 4.12x quicker.
    
    ---- FIXED_POINT (iteration, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 89.08 µs.
    RustyLab ms per call: 0.09 ms.
    
    SciPy function µs per call: 323.82 µs.
    SciPy function ms per call: 0.32 ms.
    
    RustyLab is 3.64x quicker.
    
    ---- FIXED_POINT (del2, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 38063.58 µs.
    RustyLab ms per call: 38.06 ms.
    
    SciPy function µs per call: 108849.13 µs.
    SciPy function ms per call: 108.85 ms.
    
    RustyLab is 2.86x quicker.
    
    ---- FIXED_POINT (iteration, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 71001.42 µs.
    RustyLab ms per call: 71.00 ms.
    
    SciPy function µs per call: 168308.47 µs.
    SciPy function ms per call: 168.31 ms.
    
    RustyLab is 2.37x quicker.
    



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
    
    RustyLab µs per call: 3.65 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 31.36 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 8.59x quicker.
    
    ---- BRENTQ ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.74 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 11.11 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 6.37x quicker.
    
    ---- BRENTH ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.63 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 9.67 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 5.94x quicker.
    
    ---- RIDDER ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.01 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 10.56x quicker.
    
    ---- TOMS748 ----
    Number of runs: 100.
    
    RustyLab µs per call: 4.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 297.84 µs.
    SciPy function ms per call: 0.30 ms.
    
    RustyLab is 71.36x quicker.
    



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
    
    RustyLab µs per call: 2.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 13.12 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 5.91x quicker.
    
    ---- ROOT_SCALAR (x0, newton, fprime=True) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.89 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.18 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 30.84x quicker.
    
    ---- ROOT_SCALAR (x0, newton, no derivative) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.45 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 254.67 µs.
    SciPy function ms per call: 0.25 ms.
    
    RustyLab is 176.13x quicker.
    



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

    On average, RustyLab is 8.70x quicker than alternative module(s).
    RustyLab was slower in 1 out of 34 individual tests (2.9%).

