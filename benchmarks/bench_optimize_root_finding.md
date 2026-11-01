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
    Benchmark execution: 01 November 2026 (13:43:20) (Timezone: GMT)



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
    
    RustyLab µs per call: 0.98 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 83.03 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 84.37x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.38 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 54.73 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 39.70x quicker.
    Number of runs: 100.
    
    RustyLab µs per call: 1.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 44.66 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 33.56x quicker.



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
    
    RustyLab µs per call: 1.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 75.71 µs.
    SciPy function ms per call: 0.08 ms.
    
    RustyLab is 56.62x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.68 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 57.31 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 34.13x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.84 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 42.89 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 23.25x quicker.
    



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
    
    RustyLab µs per call: 88.50 µs.
    RustyLab ms per call: 0.09 ms.
    
    SciPy function µs per call: 190.95 µs.
    SciPy function ms per call: 0.19 ms.
    
    RustyLab is 2.16x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 88.36 µs.
    RustyLab ms per call: 0.09 ms.
    
    SciPy function µs per call: 112.49 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 1.27x quicker.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 75.40 µs.
    RustyLab ms per call: 0.08 ms.
    
    SciPy function µs per call: 111.17 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 1.47x quicker.
    
    ---- NEWTON (secant, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 70042.17 µs.
    RustyLab ms per call: 70.04 ms.
    
    SciPy function µs per call: 136422.93 µs.
    SciPy function ms per call: 136.42 ms.
    
    RustyLab is 1.95x quicker.
    
    ---- NEWTON (newton-raphson, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 67664.03 µs.
    RustyLab ms per call: 67.66 ms.
    
    SciPy function µs per call: 78986.22 µs.
    SciPy function ms per call: 78.99 ms.
    
    RustyLab is 1.17x quicker.
    
    ---- NEWTON (halley, real x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 66130.99 µs.
    RustyLab ms per call: 66.13 ms.
    
    SciPy function µs per call: 85676.24 µs.
    SciPy function ms per call: 85.68 ms.
    
    RustyLab is 1.30x quicker.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 160.80 µs.
    RustyLab ms per call: 0.16 ms.
    
    SciPy function µs per call: 171.60 µs.
    SciPy function ms per call: 0.17 ms.
    
    RustyLab is 1.07x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 127.95 µs.
    RustyLab ms per call: 0.13 ms.
    
    SciPy function µs per call: 107.13 µs.
    SciPy function ms per call: 0.11 ms.
    
    RustyLab is 0.84x slower.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 100. Elements per call: 1,000.
    
    RustyLab µs per call: 181.92 µs.
    RustyLab ms per call: 0.18 ms.
    
    SciPy function µs per call: 119.87 µs.
    SciPy function ms per call: 0.12 ms.
    
    RustyLab is 0.66x slower.
    
    ---- NEWTON (secant, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 117187.01 µs.
    RustyLab ms per call: 117.19 ms.
    
    SciPy function µs per call: 204907.54 µs.
    SciPy function ms per call: 204.91 ms.
    
    RustyLab is 1.75x quicker.
    
    ---- NEWTON (newton-raphson, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 116668.00 µs.
    RustyLab ms per call: 116.67 ms.
    
    SciPy function µs per call: 126775.41 µs.
    SciPy function ms per call: 126.78 ms.
    
    RustyLab is 1.09x quicker.
    
    ---- NEWTON (halley, complex x0) ----
    Number of runs: 20. Elements per call: 1,000,000.
    
    RustyLab µs per call: 109215.23 µs.
    RustyLab ms per call: 109.22 ms.
    
    SciPy function µs per call: 141122.27 µs.
    SciPy function ms per call: 141.12 ms.
    
    RustyLab is 1.29x quicker.
    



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
    
    RustyLab µs per call: 3.55 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.22 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 8.52x quicker.
    
    ---- BRENTQ ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 9.01 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 8.37x quicker.
    
    ---- BRENTH ----
    Number of runs: 100.
    
    RustyLab µs per call: 0.98 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.21 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 8.42x quicker.
    
    ---- RIDDER ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 11.20 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 8.22x quicker.
    
    ---- TOMS748 ----
    Number of runs: 100.
    
    RustyLab µs per call: 1.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 308.93 µs.
    SciPy function ms per call: 0.31 ms.
    
    RustyLab is 287.69x quicker.
    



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
    
    RustyLab µs per call: 1.68 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.00 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 8.35x quicker.
    
    ---- ROOT_SCALAR (x0, newton, fprime=True) ----
    Number of runs: 100.
    
    RustyLab µs per call: 3.46 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 72.63 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 20.96x quicker.
    
    ---- ROOT_SCALAR (x0, newton, no derivative) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.53 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 323.29 µs.
    SciPy function ms per call: 0.32 ms.
    
    RustyLab is 127.85x quicker.
    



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

    On average, RustyLab is 6.68x quicker than alternative module(s).
    RustyLab was slower in 2 out of 26 individual tests (7.7%).

