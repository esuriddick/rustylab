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
import rustylab.integrate as rl
import scipy
import scipy.integrate as sc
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
    Benchmark execution: 21 December 2026 (15:40:55) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []

def compare(label, rustylab_fn, scipy_fn, runs, value = lambda result: result, rtol = 1e-7, atol = 1e-12):
    # Both libraries must give the same answer before either is timed. `value` picks the
    # number(s) to compare out of each result. Doubles as a warm-up before the first run.
    rustylab_value, scipy_value = value(rustylab_fn()), value(scipy_fn())
    assert np.allclose(rustylab_value, scipy_value, rtol = rtol, atol = atol), (label, rustylab_value, scipy_value)

    rustylab_time_per_call = timeit(rustylab_fn, number = runs) / runs
    alt_func_time_per_call = timeit(scipy_fn, number = runs) / runs

    print(f"---- {label} ----")
    print(f"Number of runs: {runs}.")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")

```


```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION QUAD
#-----------------------------------------------------------------------------#
# One case per route through QUADPACK: QAGS, QAGI, QAGP and the weighted QAWO, QAWF,
# QAWS and QAWC. The callbacks are plain Python scalars, as quad calls them one at a time.
RUNS = 100
first = lambda result: result[0]

cases = {
    "smooth, finite":         dict(func = lambda x: math.exp(-x * x), a = 0.0, b = 3.0),
    "infinite range":         dict(func = lambda x: math.exp(-x * x), a = -np.inf, b = np.inf),
    "endpoint singularity":   dict(func = lambda x: math.log(x), a = 0.0, b = 1.0),
    "kink, points":           dict(func = lambda x: abs(x - 1 / 3), a = 0.0, b = 1.0, points = [1 / 3]),
    "args":                   dict(func = lambda x, c: math.exp(-c * x * x), a = 0.0, b = 3.0, args = (2.0,)),
    "weight='cos', finite":   dict(func = lambda x: math.exp(-x), a = 0.0, b = 10.0, weight = "cos", wvar = 50.0),
    "weight='sin', infinite": dict(func = lambda x: math.exp(-x), a = 0.0, b = np.inf, weight = "sin", wvar = 5.0),
    "weight='alg'":           dict(func = lambda x: math.cos(x), a = 0.0, b = 1.0, weight = "alg", wvar = (-0.5, 0.0)),
    "weight='cauchy'":        dict(func = lambda x: math.exp(x), a = 0.0, b = 2.0, weight = "cauchy", wvar = 1.0),
}
for label, kwargs in cases.items():
    compare(f"QUAD ({label})", lambda: rl.quad(**kwargs), lambda: sc.quad(**kwargs), RUNS, first)
```

    ---- QUAD (smooth, finite) ----
    Number of runs: 100.
    
    RustyLab µs per call: 3.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 4.28 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.33x quicker.
    
    ---- QUAD (infinite range) ----
    Number of runs: 100.
    
    RustyLab µs per call: 37.40 µs.
    RustyLab ms per call: 0.04 ms.
    
    SciPy function µs per call: 33.23 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 0.89x slower.
    
    ---- QUAD (endpoint singularity) ----
    Number of runs: 100.
    
    RustyLab µs per call: 29.98 µs.
    RustyLab ms per call: 0.03 ms.
    
    SciPy function µs per call: 26.47 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 0.88x slower.
    
    ---- QUAD (kink, points) ----
    Number of runs: 100.
    
    RustyLab µs per call: 5.87 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 15.56 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 2.65x quicker.
    
    ---- QUAD (args) ----
    Number of runs: 100.
    
    RustyLab µs per call: 12.79 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 10.33 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 0.81x slower.
    
    ---- QUAD (weight='cos', finite) ----
    Number of runs: 100.
    
    RustyLab µs per call: 19.09 µs.
    RustyLab ms per call: 0.02 ms.
    
    SciPy function µs per call: 5.54 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 0.29x slower.
    
    ---- QUAD (weight='sin', infinite) ----
    Number of runs: 100.
    
    RustyLab µs per call: 36.92 µs.
    RustyLab ms per call: 0.04 ms.
    
    SciPy function µs per call: 26.35 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 0.71x slower.
    
    ---- QUAD (weight='alg') ----
    Number of runs: 100.
    
    RustyLab µs per call: 8.44 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 7.35 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 0.87x slower.
    
    ---- QUAD (weight='cauchy') ----
    Number of runs: 100.
    
    RustyLab µs per call: 3.71 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 5.11 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 1.38x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION QUAD_VEC
#-----------------------------------------------------------------------------#
RUNS = 100
alpha = np.linspace(1.0, 10.0, 100)   # 100 components per evaluation

for norm in ("2", "max"):
    compare(f"QUAD_VEC (100 components, norm='{norm}')",
            lambda: rl.quad_vec(lambda x: np.exp(-alpha * x), 0.0, 1.0, norm = norm),
            lambda: sc.quad_vec(lambda x: np.exp(-alpha * x), 0.0, 1.0, norm = norm),
            RUNS, first)

compare("QUAD_VEC (100 components, infinite range)",
        lambda: rl.quad_vec(lambda x: np.exp(-alpha * x * x), 0.0, np.inf),
        lambda: sc.quad_vec(lambda x: np.exp(-alpha * x * x), 0.0, np.inf),
        RUNS, first)
```

    ---- QUAD_VEC (100 components, norm='2') ----
    Number of runs: 100.
    
    RustyLab µs per call: 175.47 µs.
    RustyLab ms per call: 0.18 ms.
    
    SciPy function µs per call: 327.76 µs.
    SciPy function ms per call: 0.33 ms.
    
    RustyLab is 1.87x quicker.
    
    ---- QUAD_VEC (100 components, norm='max') ----
    Number of runs: 100.
    
    RustyLab µs per call: 201.97 µs.
    RustyLab ms per call: 0.20 ms.
    
    SciPy function µs per call: 314.81 µs.
    SciPy function ms per call: 0.31 ms.
    
    RustyLab is 1.56x quicker.
    
    ---- QUAD_VEC (100 components, infinite range) ----
    Number of runs: 100.
    
    RustyLab µs per call: 527.14 µs.
    RustyLab ms per call: 0.53 ms.
    
    SciPy function µs per call: 1138.40 µs.
    SciPy function ms per call: 1.14 ms.
    
    RustyLab is 2.16x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTIONS DBLQUAD, TPLQUAD, NQUAD
#-----------------------------------------------------------------------------#
# Nested quad: the inner integral is a whole quad call per outer node, so these are
# dominated by the number of Python callbacks.
RUNS = 20

compare("DBLQUAD (curved region)",
        lambda: rl.dblquad(lambda y, x: math.exp(-x * x - y * y), 0.0, 1.0, 0.0, lambda x: x),
        lambda: sc.dblquad(lambda y, x: math.exp(-x * x - y * y), 0.0, 1.0, 0.0, lambda x: x),
        RUNS, first)

compare("TPLQUAD (simplex)",
        lambda: rl.tplquad(lambda z, y, x: x * y * z, 0.0, 1.0, 0.0, lambda x: 1 - x, 0.0, lambda x, y: 1 - x - y),
        lambda: sc.tplquad(lambda z, y, x: x * y * z, 0.0, 1.0, 0.0, lambda x: 1 - x, 0.0, lambda x, y: 1 - x - y),
        RUNS, first)

compare("NQUAD (3-D cube)",
        lambda: rl.nquad(lambda x, y, z: math.exp(-x * x - y * y - z * z), [[0, 1]] * 3),
        lambda: sc.nquad(lambda x, y, z: math.exp(-x * x - y * y - z * z), [[0, 1]] * 3),
        RUNS, first)
```

    ---- DBLQUAD (curved region) ----
    Number of runs: 20.
    
    RustyLab µs per call: 55.35 µs.
    RustyLab ms per call: 0.06 ms.
    
    SciPy function µs per call: 88.39 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 1.60x quicker.
    
    ---- TPLQUAD (simplex) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1083.81 µs.
    RustyLab ms per call: 1.08 ms.
    
    SciPy function µs per call: 1685.78 µs.
    SciPy function ms per call: 1.69 ms.
    
    RustyLab is 1.56x quicker.
    
    ---- NQUAD (3-D cube) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1324.21 µs.
    RustyLab ms per call: 1.32 ms.
    
    SciPy function µs per call: 1831.58 µs.
    SciPy function ms per call: 1.83 ms.
    
    RustyLab is 1.38x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION FIXED_QUAD
#-----------------------------------------------------------------------------#
RUNS = 100

for n in (5, 50):
    compare(f"FIXED_QUAD (n={n})",
            lambda: rl.fixed_quad(np.sin, 0.0, np.pi, n = n),
            lambda: sc.fixed_quad(np.sin, 0.0, np.pi, n = n),
            RUNS, first)
```

    ---- FIXED_QUAD (n=5) ----
    Number of runs: 100.
    
    RustyLab µs per call: 4.02 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.96 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 2.72x quicker.
    
    ---- FIXED_QUAD (n=50) ----
    Number of runs: 100.
    
    RustyLab µs per call: 25.06 µs.
    RustyLab ms per call: 0.03 ms.
    
    SciPy function µs per call: 10.48 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 0.42x slower.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION TANHSINH
#-----------------------------------------------------------------------------#
# Elementwise: one call integrates a whole array of problems, each to its own tolerance.
RUNS = 20
integral = lambda result: result.integral

compare("TANHSINH (scalar, infinite range)",
        lambda: rl.tanhsinh(lambda x: np.exp(-x**2), 0.0, np.inf),
        lambda: sc.tanhsinh(lambda x: np.exp(-x**2), 0.0, np.inf),
        RUNS, integral)

for n, RUNS in ((1_000, 20), (100_000, 5)):
    c = np.linspace(0.5, 5.0, n)
    compare(f"TANHSINH (array, {n:,} integrals)",
            lambda: rl.tanhsinh(lambda x, c: np.exp(-c * x**2), 0.0, 1.0, args = (c,)),
            lambda: sc.tanhsinh(lambda x, c: np.exp(-c * x**2), 0.0, 1.0, args = (c,)),
            RUNS, integral)
```

    ---- TANHSINH (scalar, infinite range) ----
    Number of runs: 20.
    
    RustyLab µs per call: 73.95 µs.
    RustyLab ms per call: 0.07 ms.
    
    SciPy function µs per call: 1117.15 µs.
    SciPy function ms per call: 1.12 ms.
    
    RustyLab is 15.11x quicker.
    
    ---- TANHSINH (array, 1,000 integrals) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1476.21 µs.
    RustyLab ms per call: 1.48 ms.
    
    SciPy function µs per call: 2136.07 µs.
    SciPy function ms per call: 2.14 ms.
    
    RustyLab is 1.45x quicker.
    


    <positron-console-cell-38>:9: RuntimeWarning: overflow encountered in square


    ---- TANHSINH (array, 100,000 integrals) ----
    Number of runs: 5.
    
    RustyLab µs per call: 209197.28 µs.
    RustyLab ms per call: 209.20 ms.
    
    SciPy function µs per call: 291448.13 µs.
    SciPy function ms per call: 291.45 ms.
    
    RustyLab is 1.39x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION NSUM
#-----------------------------------------------------------------------------#
# SciPy takes about 10 s per call at 100,000 series, so the array case stops at 10,000.
RUNS = 20
total = lambda result: result.sum

compare("NSUM (scalar, infinite series)",
        lambda: rl.nsum(lambda k: 1 / k**2, 1, np.inf),
        lambda: sc.nsum(lambda k: 1 / k**2, 1, np.inf),
        RUNS, total)

for n, RUNS in ((1_000, 20), (10_000, 3)):
    p = np.linspace(2.0, 5.0, n)
    compare(f"NSUM (array, {n:,} series)",
            lambda: rl.nsum(lambda k, p: 1 / k**p, 1, np.inf, args = (p,)),
            lambda: sc.nsum(lambda k, p: 1 / k**p, 1, np.inf, args = (p,)),
            RUNS, total)
```

    ---- NSUM (scalar, infinite series) ----
    Number of runs: 20.
    
    RustyLab µs per call: 58.71 µs.
    RustyLab ms per call: 0.06 ms.
    
    SciPy function µs per call: 1646.30 µs.
    SciPy function ms per call: 1.65 ms.
    
    RustyLab is 28.04x quicker.
    


    <positron-console-cell-39>:9: RuntimeWarning: overflow encountered in square
    <positron-console-cell-39>:16: RuntimeWarning: overflow encountered in power


    ---- NSUM (array, 1,000 series) ----
    Number of runs: 20.
    
    RustyLab µs per call: 2357.58 µs.
    RustyLab ms per call: 2.36 ms.
    
    SciPy function µs per call: 104273.69 µs.
    SciPy function ms per call: 104.27 ms.
    
    RustyLab is 44.23x quicker.
    
    ---- NSUM (array, 10,000 series) ----
    Number of runs: 3.
    
    RustyLab µs per call: 28671.11 µs.
    RustyLab ms per call: 28.67 ms.
    
    SciPy function µs per call: 1048709.84 µs.
    SciPy function ms per call: 1048.71 ms.
    
    RustyLab is 36.58x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION CUBATURE
#-----------------------------------------------------------------------------#
RUNS = 20
estimate = lambda result: result.estimate
gaussian = lambda x: np.exp(-np.sum(x**2, axis = -1))

for dim in (2, 3):
    for rule in ("gk21", "genz-malik"):
        compare(f"CUBATURE ({dim}-D, rule='{rule}')",
                lambda: rl.cubature(gaussian, np.zeros(dim), np.ones(dim), rule = rule),
                lambda: sc.cubature(gaussian, np.zeros(dim), np.ones(dim), rule = rule),
                RUNS, estimate)

compare("CUBATURE (2-D, 100 components)",
        lambda: rl.cubature(lambda x: gaussian(x)[:, None] * alpha, np.zeros(2), np.ones(2)),
        lambda: sc.cubature(lambda x: gaussian(x)[:, None] * alpha, np.zeros(2), np.ones(2)),
        RUNS, estimate)
```

    ---- CUBATURE (2-D, rule='gk21') ----
    Number of runs: 20.
    
    RustyLab µs per call: 50.90 µs.
    RustyLab ms per call: 0.05 ms.
    
    SciPy function µs per call: 255.89 µs.
    SciPy function ms per call: 0.26 ms.
    
    RustyLab is 5.03x quicker.
    
    ---- CUBATURE (2-D, rule='genz-malik') ----
    Number of runs: 20.
    
    RustyLab µs per call: 305.45 µs.
    RustyLab ms per call: 0.31 ms.
    
    SciPy function µs per call: 2581.18 µs.
    SciPy function ms per call: 2.58 ms.
    
    RustyLab is 8.45x quicker.
    
    ---- CUBATURE (3-D, rule='gk21') ----
    Number of runs: 20.
    
    RustyLab µs per call: 309.70 µs.
    RustyLab ms per call: 0.31 ms.
    
    SciPy function µs per call: 863.52 µs.
    SciPy function ms per call: 0.86 ms.
    
    RustyLab is 2.79x quicker.
    
    ---- CUBATURE (3-D, rule='genz-malik') ----
    Number of runs: 20.
    
    RustyLab µs per call: 2361.27 µs.
    RustyLab ms per call: 2.36 ms.
    
    SciPy function µs per call: 17485.43 µs.
    SciPy function ms per call: 17.49 ms.
    
    RustyLab is 7.41x quicker.
    
    ---- CUBATURE (2-D, 100 components) ----
    Number of runs: 20.
    
    RustyLab µs per call: 208.04 µs.
    RustyLab ms per call: 0.21 ms.
    
    SciPy function µs per call: 342.98 µs.
    SciPy function ms per call: 0.34 ms.
    
    RustyLab is 1.65x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTIONS LEBEDEV_RULE, NEWTON_COTES
#-----------------------------------------------------------------------------#
RUNS = 100

# The two return the same points and weights in a different order, so they are compared by
# what they are for: the integral of a test polynomial over the sphere.
def lebedev_integral(result):
    x, w = result
    return w @ (x[0]**2 * x[1]**4 + x[2]**2)

for n in (3, 131):
    compare(f"LEBEDEV_RULE (n={n})", lambda: rl.lebedev_rule(n), lambda: sc.lebedev_rule(n), RUNS, lebedev_integral)

compare("NEWTON_COTES (rn=10, equally spaced)", lambda: rl.newton_cotes(10), lambda: sc.newton_cotes(10), RUNS, first)

positions = np.array([0.0, 1.0, 1.6, 3.3, 4.0])
compare("NEWTON_COTES (unequally spaced)", lambda: rl.newton_cotes(positions), lambda: sc.newton_cotes(positions), RUNS, first)
```

    ---- LEBEDEV_RULE (n=3) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.61 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.26 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 3.93x quicker.
    
    ---- LEBEDEV_RULE (n=131) ----
    Number of runs: 100.
    
    RustyLab µs per call: 38.30 µs.
    RustyLab ms per call: 0.04 ms.
    
    SciPy function µs per call: 1433.63 µs.
    SciPy function ms per call: 1.43 ms.
    
    RustyLab is 37.43x quicker.
    
    ---- NEWTON_COTES (rn=10, equally spaced) ----
    Number of runs: 100.
    
    RustyLab µs per call: 4.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.38 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 0.53x slower.
    
    ---- NEWTON_COTES (unequally spaced) ----
    Number of runs: 100.
    
    RustyLab µs per call: 3.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.34 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 6.29x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTIONS TRAPEZOID, SIMPSON, CUMULATIVE_TRAPEZOID, CUMULATIVE_SIMPSON
#-----------------------------------------------------------------------------#
# Sampled data, given both as `x` (any spacing) and as `dx` (even spacing), which take
# different code paths.
for n, RUNS in ((1_001, 100), (1_000_001, 20)):
    x = np.linspace(0.0, 10.0, n)
    y = np.sin(x)

    for name in ("trapezoid", "simpson"):
        rl_func, sc_func = getattr(rl, name), getattr(sc, name)
        compare(f"{name.upper()} (x, {n:,} samples)", lambda: rl_func(y, x = x), lambda: sc_func(y, x = x), RUNS)
        compare(f"{name.upper()} (dx, {n:,} samples)", lambda: rl_func(y, dx = x[1]), lambda: sc_func(y, dx = x[1]), RUNS)

    for name in ("cumulative_trapezoid", "cumulative_simpson"):
        rl_func, sc_func = getattr(rl, name), getattr(sc, name)
        compare(f"{name.upper()} (x, {n:,} samples)", lambda: rl_func(y, x = x, initial = 0), lambda: sc_func(y, x = x, initial = 0), RUNS)
```

    ---- TRAPEZOID (x, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 6.03 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 7.98 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 1.32x quicker.
    
    ---- TRAPEZOID (dx, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 3.75 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 5.40 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 1.44x quicker.
    
    ---- SIMPSON (x, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 11.33 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 62.36 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 5.50x quicker.
    
    ---- SIMPSON (dx, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.79 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.93 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 3.21x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (x, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 7.21 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 19.00 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 2.63x quicker.
    
    ---- CUMULATIVE_SIMPSON (x, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 13.50 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 57.29 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 4.24x quicker.
    
    ---- TRAPEZOID (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1937.13 µs.
    RustyLab ms per call: 1.94 ms.
    
    SciPy function µs per call: 1888.46 µs.
    SciPy function ms per call: 1.89 ms.
    
    RustyLab is 0.97x slower.
    
    ---- TRAPEZOID (dx, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 814.62 µs.
    RustyLab ms per call: 0.81 ms.
    
    SciPy function µs per call: 1364.70 µs.
    SciPy function ms per call: 1.36 ms.
    
    RustyLab is 1.68x quicker.
    
    ---- SIMPSON (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1892.49 µs.
    RustyLab ms per call: 1.89 ms.
    
    SciPy function µs per call: 9607.68 µs.
    SciPy function ms per call: 9.61 ms.
    
    RustyLab is 5.08x quicker.
    
    ---- SIMPSON (dx, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 747.64 µs.
    RustyLab ms per call: 0.75 ms.
    
    SciPy function µs per call: 949.52 µs.
    SciPy function ms per call: 0.95 ms.
    
    RustyLab is 1.27x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 4381.43 µs.
    RustyLab ms per call: 4.38 ms.
    
    SciPy function µs per call: 4951.89 µs.
    SciPy function ms per call: 4.95 ms.
    
    RustyLab is 1.13x quicker.
    
    ---- CUMULATIVE_SIMPSON (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 5127.28 µs.
    RustyLab ms per call: 5.13 ms.
    
    SciPy function µs per call: 33278.47 µs.
    SciPy function ms per call: 33.28 ms.
    
    RustyLab is 6.49x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION ROMB
#-----------------------------------------------------------------------------#
RUNS = 20

for k in (10, 20):
    y = np.sin(np.linspace(0.0, 10.0, 2**k + 1))
    dx = 10.0 / 2**k
    compare(f"ROMB (2**{k} + 1 samples)", lambda: rl.romb(y, dx = dx), lambda: sc.romb(y, dx = dx), RUNS)
```

    ---- ROMB (2**10 + 1 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 5.22 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 37.32 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 7.15x quicker.
    
    ---- ROMB (2**20 + 1 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 3977.30 µs.
    RustyLab ms per call: 3.98 ms.
    
    SciPy function µs per call: 549.40 µs.
    SciPy function ms per call: 0.55 ms.
    
    RustyLab is 0.14x slower.
    



```python
#-----------------------------------------------------------------------------#
# ---- SAMPLED DATA - 2-D ARRAYS - 1,000 x 1,000
#-----------------------------------------------------------------------------#
# Along the contiguous axis (-1) and across it (0).
RUNS = 20
Y = np.sin(np.linspace(0.0, 10.0, 1_000))[:, None] * np.linspace(1.0, 2.0, 1_000)

for name in ("trapezoid", "simpson", "cumulative_trapezoid", "cumulative_simpson"):
    rl_func, sc_func = getattr(rl, name), getattr(sc, name)
    for axis in (0, -1):
        compare(f"{name.upper()} (axis={axis})", lambda: rl_func(Y, dx = 0.01, axis = axis), lambda: sc_func(Y, dx = 0.01, axis = axis), RUNS)
```

    ---- TRAPEZOID (axis=0) ----
    Number of runs: 20.
    
    RustyLab µs per call: 993.46 µs.
    RustyLab ms per call: 0.99 ms.
    
    SciPy function µs per call: 1109.54 µs.
    SciPy function ms per call: 1.11 ms.
    
    RustyLab is 1.12x quicker.
    
    ---- TRAPEZOID (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 800.06 µs.
    RustyLab ms per call: 0.80 ms.
    
    SciPy function µs per call: 1402.86 µs.
    SciPy function ms per call: 1.40 ms.
    
    RustyLab is 1.75x quicker.
    
    ---- SIMPSON (axis=0) ----
    Number of runs: 20.
    
    RustyLab µs per call: 883.42 µs.
    RustyLab ms per call: 0.88 ms.
    
    SciPy function µs per call: 905.27 µs.
    SciPy function ms per call: 0.91 ms.
    
    RustyLab is 1.02x quicker.
    
    ---- SIMPSON (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 807.92 µs.
    RustyLab ms per call: 0.81 ms.
    
    SciPy function µs per call: 1142.55 µs.
    SciPy function ms per call: 1.14 ms.
    
    RustyLab is 1.41x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (axis=0) ----
    Number of runs: 20.
    
    RustyLab µs per call: 2786.83 µs.
    RustyLab ms per call: 2.79 ms.
    
    SciPy function µs per call: 4742.91 µs.
    SciPy function ms per call: 4.74 ms.
    
    RustyLab is 1.70x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1865.98 µs.
    RustyLab ms per call: 1.87 ms.
    
    SciPy function µs per call: 4227.38 µs.
    SciPy function ms per call: 4.23 ms.
    
    RustyLab is 2.27x quicker.
    
    ---- CUMULATIVE_SIMPSON (axis=0) ----
    Number of runs: 20.
    
    RustyLab µs per call: 3294.00 µs.
    RustyLab ms per call: 3.29 ms.
    
    SciPy function µs per call: 14147.91 µs.
    SciPy function ms per call: 14.15 ms.
    
    RustyLab is 4.30x quicker.
    
    ---- CUMULATIVE_SIMPSON (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 2081.58 µs.
    RustyLab ms per call: 2.08 ms.
    
    SciPy function µs per call: 14319.36 µs.
    SciPy function ms per call: 14.32 ms.
    
    RustyLab is 6.88x quicker.
    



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

    On average, RustyLab is 2.36x quicker than alternative module(s).
    RustyLab was slower in 10 out of 54 individual tests (18.5%).

