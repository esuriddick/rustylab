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
    Benchmark execution: 01 November 2026 (11:16:36) (Timezone: GMT)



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
    
    RustyLab µs per call: 1.01 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 72.63 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 71.66x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.32 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 53.49 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 40.54x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 37.34 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 29.00x quicker.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - COMPLEX X0
#-----------------------------------------------------------------------------#
RUNS = 100

cases = {
    "secant":         dict(),
    "newton-raphson": dict(fprime=lambda z: 2 * z),
    "halley":         dict(fprime=lambda z: 2 * z, fprime2=lambda z: 2),
}
for label, kwargs in cases.items():
    rustylab_time_per_call = timeit(lambda: rl.newton(lambda z: z**2 + 1, 0.5 + 0.5j, **kwargs), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc.newton(lambda z: z**2 + 1, 0.5 + 0.5j, **kwargs), number = RUNS) / RUNS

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
    
    RustyLab µs per call: 1.50 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 94.45 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 62.87x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.75 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 70.92 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 25.81x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.91 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 39.84 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 20.91x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION NEWTON - ARRAY X0
#-----------------------------------------------------------------------------#
# 1,000 elements stay below ROOT_PAR_MIN_ELEMS, 1 million run on the crate pool.
# tol is passed to both, as SciPy's default (1.48e-8) would otherwise stop it
# short of RustyLab's (1e-12).
TOL = 1e-12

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
            assert np.allclose(rl.newton(f, x0, args=(a,), tol=TOL, **kwargs), sc.newton(f, x0, args=(a,), tol=TOL, **kwargs))

            rustylab_time_per_call = timeit(lambda: rl.newton(f, x0, args=(a,), tol=TOL, **kwargs), number = RUNS) / RUNS
            alt_func_time_per_call = timeit(lambda: sc.newton(f, x0, args=(a,), tol=TOL, **kwargs), number = RUNS) / RUNS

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
    
    RustyLab µs per call: 136.84 µs.
    RustyLab ms per call: 0.14 ms.
    
    SciPy function µs per call: 181.12 µs.
    SciPy function ms per call: 0.18 ms.
    
    RustyLab is 1.32x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 141.93 µs.
    RustyLab ms per call: 0.14 ms.
    
    SciPy function µs per call: 106.98 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 0.75x slower.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 130.16 µs.
    RustyLab ms per call: 0.13 ms.
    
    SciPy function µs per call: 114.75 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 0.88x slower.
    
    ---- NEWTON (secant, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 125946.01 µs.
    RustyLab ms per call: 125.95 ms.
    
    SciPy function µs per call: 113669.96 µs.
    SciPy function ms per call: 113.67 ms.
    
    RustyLab is 0.90x slower.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 138985.32 µs.
    RustyLab ms per call: 138.99 ms.
    
    SciPy function µs per call: 67112.98 µs.
    SciPy function ms per call: 67.11 ms.
    
    RustyLab is 0.48x slower.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 137456.60 µs.
    RustyLab ms per call: 137.46 ms.
    
    SciPy function µs per call: 72637.48 µs.
    SciPy function ms per call: 72.64 ms.
    
    RustyLab is 0.53x slower.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 225.92 µs.
    RustyLab ms per call: 0.23 ms.
    
    SciPy function µs per call: 159.13 µs.
    SciPy function ms per call: 0.16 ms.
    
    RustyLab is 0.70x slower.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 187.00 µs.
    RustyLab ms per call: 0.19 ms.
    
    SciPy function µs per call: 100.59 µs.
    SciPy function ms per call: 0.10 ms.
    
    RustyLab is 0.54x slower.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 233.18 µs.
    RustyLab ms per call: 0.23 ms.
    
    SciPy function µs per call: 110.46 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 0.47x slower.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 212053.61 µs.
    RustyLab ms per call: 212.05 ms.
    
    SciPy function µs per call: 176179.79 µs.
    SciPy function ms per call: 176.18 ms.
    
    RustyLab is 0.83x slower.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 269440.50 µs.
    RustyLab ms per call: 269.44 ms.
    
    SciPy function µs per call: 108708.10 µs.
    SciPy function ms per call: 108.71 ms.
    
    RustyLab is 0.40x slower.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 259348.14 µs.
    RustyLab ms per call: 259.35 ms.
    
    SciPy function µs per call: 119653.17 µs.
    SciPy function ms per call: 119.65 ms.
    
    RustyLab is 0.46x slower.
    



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
    
    RustyLab µs per call: 3.70 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.50 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 7.97x quicker.
    
    ---- BRENTQ ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.07 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.64x quicker.
    
    ---- BRENTH ----
    Number of runs: 100.
    
    RustyLab µs per call: 0.96 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 7.47 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.79x quicker.
    
    ---- RIDDER ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 9.86 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 7.67x quicker.
    
    ---- TOMS748 ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 248.80 µs.
    SciPy function ms per call: 0.25 ms.
    
    RustyLab is 235.12x quicker.
    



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
    
    RustyLab µs per call: 1.50 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 12.73 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 8.51x quicker.
    
    ---- ROOT_SCALAR (x0, newton, fprime=True) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.49 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 66.94 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 26.87x quicker.
    
    ---- ROOT_SCALAR (x0, newton, no derivative) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.44 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 304.05 µs.
    SciPy function ms per call: 0.30 ms.
    
    RustyLab is 210.79x quicker.
    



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

    On average, RustyLab is 4.85x quicker than alternative module(s).
    RustyLab was slower in 11 out of 26 individual tests (42.3%).

