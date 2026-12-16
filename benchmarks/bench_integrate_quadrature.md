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
    NumPy version: 2.5.2
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 15 December 2026 (11:40:46) (Timezone: GMT)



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
    
    RustyLab µs per call: 1.97 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.67 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.36x quicker.
    
    ---- QUAD (infinite range) ----
    Number of runs: 100.
    
    RustyLab µs per call: 22.52 µs.
    RustyLab ms per call: 0.02 ms.
    
    SciPy function µs per call: 21.47 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 0.95x slower.
    
    ---- QUAD (endpoint singularity) ----
    Number of runs: 100.
    
    RustyLab µs per call: 24.95 µs.
    RustyLab ms per call: 0.02 ms.
    
    SciPy function µs per call: 18.47 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 0.74x slower.
    
    ---- QUAD (kink, points) ----
    Number of runs: 100.
    
    RustyLab µs per call: 4.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 11.52 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 2.83x quicker.
    
    ---- QUAD (args) ----
    Number of runs: 100.
    
    RustyLab µs per call: 10.04 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 8.19 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 0.82x slower.
    
    ---- QUAD (weight='cos', finite) ----
    Number of runs: 100.
    
    RustyLab µs per call: 12.76 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 4.32 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 0.34x slower.
    
    ---- QUAD (weight='sin', infinite) ----
    Number of runs: 100.
    
    RustyLab µs per call: 27.94 µs.
    RustyLab ms per call: 0.03 ms.
    
    SciPy function µs per call: 18.55 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 0.66x slower.
    
    ---- QUAD (weight='alg') ----
    Number of runs: 100.
    
    RustyLab µs per call: 7.21 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 4.64 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 0.64x slower.
    
    ---- QUAD (weight='cauchy') ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 3.04 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.31x quicker.
    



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
    
    RustyLab µs per call: 188.50 µs.
    RustyLab ms per call: 0.19 ms.
    
    SciPy function µs per call: 366.85 µs.
    SciPy function ms per call: 0.37 ms.
    
    RustyLab is 1.95x quicker.
    
    ---- QUAD_VEC (100 components, norm='max') ----
    Number of runs: 100.
    
    RustyLab µs per call: 214.88 µs.
    RustyLab ms per call: 0.21 ms.
    
    SciPy function µs per call: 349.46 µs.
    SciPy function ms per call: 0.35 ms.
    
    RustyLab is 1.63x quicker.
    
    ---- QUAD_VEC (100 components, infinite range) ----
    Number of runs: 100.
    
    RustyLab µs per call: 579.62 µs.
    RustyLab ms per call: 0.58 ms.
    
    SciPy function µs per call: 1242.03 µs.
    SciPy function ms per call: 1.24 ms.
    
    RustyLab is 2.14x quicker.
    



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
    
    RustyLab µs per call: 56.50 µs.
    RustyLab ms per call: 0.06 ms.
    
    SciPy function µs per call: 88.79 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 1.57x quicker.
    
    ---- TPLQUAD (simplex) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1066.66 µs.
    RustyLab ms per call: 1.07 ms.
    
    SciPy function µs per call: 1581.10 µs.
    SciPy function ms per call: 1.58 ms.
    
    RustyLab is 1.48x quicker.
    
    ---- NQUAD (3-D cube) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1326.94 µs.
    RustyLab ms per call: 1.33 ms.
    
    SciPy function µs per call: 1833.96 µs.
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
    
    RustyLab µs per call: 3.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.63 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 3.17x quicker.
    
    ---- FIXED_QUAD (n=50) ----
    Number of runs: 100.
    
    RustyLab µs per call: 28.12 µs.
    RustyLab ms per call: 0.03 ms.
    
    SciPy function µs per call: 11.18 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 0.40x slower.
    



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
    
    RustyLab µs per call: 46.59 µs.
    RustyLab ms per call: 0.05 ms.
    
    SciPy function µs per call: 788.74 µs.
    SciPy function ms per call: 0.79 ms.
    
    RustyLab is 16.93x quicker.
    
    ---- TANHSINH (array, 1,000 integrals) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1473.53 µs.
    RustyLab ms per call: 1.47 ms.
    
    SciPy function µs per call: 2393.61 µs.
    SciPy function ms per call: 2.39 ms.
    
    RustyLab is 1.62x quicker.
    


    <positron-console-cell-38>:9: RuntimeWarning: overflow encountered in square


    ---- TANHSINH (array, 100,000 integrals) ----
    Number of runs: 5.
    
    RustyLab µs per call: 192147.13 µs.
    RustyLab ms per call: 192.15 ms.
    
    SciPy function µs per call: 266820.59 µs.
    SciPy function ms per call: 266.82 ms.
    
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
    
    RustyLab µs per call: 29.13 µs.
    RustyLab ms per call: 0.03 ms.
    
    SciPy function µs per call: 1556.81 µs.
    SciPy function ms per call: 1.56 ms.
    
    RustyLab is 53.44x quicker.
    


    <positron-console-cell-39>:9: RuntimeWarning: overflow encountered in square
    <positron-console-cell-39>:16: RuntimeWarning: overflow encountered in power


    ---- NSUM (array, 1,000 series) ----
    Number of runs: 20.
    
    RustyLab µs per call: 2236.27 µs.
    RustyLab ms per call: 2.24 ms.
    
    SciPy function µs per call: 109200.59 µs.
    SciPy function ms per call: 109.20 ms.
    
    RustyLab is 48.83x quicker.
    
    ---- NSUM (array, 10,000 series) ----
    Number of runs: 3.
    
    RustyLab µs per call: 29559.64 µs.
    RustyLab ms per call: 29.56 ms.
    
    SciPy function µs per call: 1080325.55 µs.
    SciPy function ms per call: 1080.33 ms.
    
    RustyLab is 36.55x quicker.
    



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
    
    RustyLab µs per call: 28.66 µs.
    RustyLab ms per call: 0.03 ms.
    
    SciPy function µs per call: 233.42 µs.
    SciPy function ms per call: 0.23 ms.
    
    RustyLab is 8.14x quicker.
    
    ---- CUBATURE (2-D, rule='genz-malik') ----
    Number of runs: 20.
    
    RustyLab µs per call: 290.97 µs.
    RustyLab ms per call: 0.29 ms.
    
    SciPy function µs per call: 2629.16 µs.
    SciPy function ms per call: 2.63 ms.
    
    RustyLab is 9.04x quicker.
    
    ---- CUBATURE (3-D, rule='gk21') ----
    Number of runs: 20.
    
    RustyLab µs per call: 316.41 µs.
    RustyLab ms per call: 0.32 ms.
    
    SciPy function µs per call: 864.19 µs.
    SciPy function ms per call: 0.86 ms.
    
    RustyLab is 2.73x quicker.
    
    ---- CUBATURE (3-D, rule='genz-malik') ----
    Number of runs: 20.
    
    RustyLab µs per call: 2374.24 µs.
    RustyLab ms per call: 2.37 ms.
    
    SciPy function µs per call: 16955.49 µs.
    SciPy function ms per call: 16.96 ms.
    
    RustyLab is 7.14x quicker.
    
    ---- CUBATURE (2-D, 100 components) ----
    Number of runs: 20.
    
    RustyLab µs per call: 226.99 µs.
    RustyLab ms per call: 0.23 ms.
    
    SciPy function µs per call: 340.48 µs.
    SciPy function ms per call: 0.34 ms.
    
    RustyLab is 1.50x quicker.
    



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
    
    RustyLab µs per call: 2.43 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 9.00 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 3.70x quicker.
    
    ---- LEBEDEV_RULE (n=131) ----
    Number of runs: 100.
    
    RustyLab µs per call: 35.27 µs.
    RustyLab ms per call: 0.04 ms.
    
    SciPy function µs per call: 1432.50 µs.
    SciPy function ms per call: 1.43 ms.
    
    RustyLab is 40.62x quicker.
    
    ---- NEWTON_COTES (rn=10, equally spaced) ----
    Number of runs: 100.
    
    RustyLab µs per call: 4.44 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 2.37 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 0.53x slower.
    
    ---- NEWTON_COTES (unequally spaced) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.93 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.16 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 6.89x quicker.
    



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
    
    RustyLab µs per call: 9.51 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 11.32 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 1.19x quicker.
    
    ---- TRAPEZOID (dx, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 4.47 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 10.45 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 2.34x quicker.
    
    ---- SIMPSON (x, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 12.54 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 87.94 µs.
    SciPy function ms per call: 0.09 ms.
    
    RustyLab is 7.01x quicker.
    
    ---- SIMPSON (dx, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 2.70 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 8.80 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 3.26x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (x, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 8.88 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 20.19 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 2.27x quicker.
    
    ---- CUMULATIVE_SIMPSON (x, 1,001 samples) ----
    Number of runs: 100.
    
    RustyLab µs per call: 15.99 µs.
    RustyLab ms per call: 0.02 ms.
    
    SciPy function µs per call: 68.83 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 4.30x quicker.
    
    ---- TRAPEZOID (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1754.03 µs.
    RustyLab ms per call: 1.75 ms.
    
    SciPy function µs per call: 1830.50 µs.
    SciPy function ms per call: 1.83 ms.
    
    RustyLab is 1.04x quicker.
    
    ---- TRAPEZOID (dx, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 761.22 µs.
    RustyLab ms per call: 0.76 ms.
    
    SciPy function µs per call: 1195.46 µs.
    SciPy function ms per call: 1.20 ms.
    
    RustyLab is 1.57x quicker.
    
    ---- SIMPSON (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1743.01 µs.
    RustyLab ms per call: 1.74 ms.
    
    SciPy function µs per call: 8914.80 µs.
    SciPy function ms per call: 8.91 ms.
    
    RustyLab is 5.11x quicker.
    
    ---- SIMPSON (dx, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 767.58 µs.
    RustyLab ms per call: 0.77 ms.
    
    SciPy function µs per call: 795.05 µs.
    SciPy function ms per call: 0.80 ms.
    
    RustyLab is 1.04x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 3112.92 µs.
    RustyLab ms per call: 3.11 ms.
    
    SciPy function µs per call: 4432.77 µs.
    SciPy function ms per call: 4.43 ms.
    
    RustyLab is 1.42x quicker.
    
    ---- CUMULATIVE_SIMPSON (x, 1,000,001 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 5057.70 µs.
    RustyLab ms per call: 5.06 ms.
    
    SciPy function µs per call: 29811.38 µs.
    SciPy function ms per call: 29.81 ms.
    
    RustyLab is 5.89x quicker.
    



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
    
    RustyLab µs per call: 5.53 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 38.53 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 6.97x quicker.
    
    ---- ROMB (2**20 + 1 samples) ----
    Number of runs: 20.
    
    RustyLab µs per call: 3914.11 µs.
    RustyLab ms per call: 3.91 ms.
    
    SciPy function µs per call: 606.05 µs.
    SciPy function ms per call: 0.61 ms.
    
    RustyLab is 0.15x slower.
    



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
    
    RustyLab µs per call: 983.50 µs.
    RustyLab ms per call: 0.98 ms.
    
    SciPy function µs per call: 1160.97 µs.
    SciPy function ms per call: 1.16 ms.
    
    RustyLab is 1.18x quicker.
    
    ---- TRAPEZOID (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 808.72 µs.
    RustyLab ms per call: 0.81 ms.
    
    SciPy function µs per call: 1431.37 µs.
    SciPy function ms per call: 1.43 ms.
    
    RustyLab is 1.77x quicker.
    
    ---- SIMPSON (axis=0) ----
    Number of runs: 20.
    
    RustyLab µs per call: 924.43 µs.
    RustyLab ms per call: 0.92 ms.
    
    SciPy function µs per call: 869.00 µs.
    SciPy function ms per call: 0.87 ms.
    
    RustyLab is 0.94x slower.
    
    ---- SIMPSON (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 727.54 µs.
    RustyLab ms per call: 0.73 ms.
    
    SciPy function µs per call: 1029.10 µs.
    SciPy function ms per call: 1.03 ms.
    
    RustyLab is 1.41x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (axis=0) ----
    Number of runs: 20.
    
    RustyLab µs per call: 2513.81 µs.
    RustyLab ms per call: 2.51 ms.
    
    SciPy function µs per call: 4087.91 µs.
    SciPy function ms per call: 4.09 ms.
    
    RustyLab is 1.63x quicker.
    
    ---- CUMULATIVE_TRAPEZOID (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1753.51 µs.
    RustyLab ms per call: 1.75 ms.
    
    SciPy function µs per call: 4051.10 µs.
    SciPy function ms per call: 4.05 ms.
    
    RustyLab is 2.31x quicker.
    
    ---- CUMULATIVE_SIMPSON (axis=0) ----
    Number of runs: 20.
    
    RustyLab µs per call: 3227.49 µs.
    RustyLab ms per call: 3.23 ms.
    
    SciPy function µs per call: 13261.08 µs.
    SciPy function ms per call: 13.26 ms.
    
    RustyLab is 4.11x quicker.
    
    ---- CUMULATIVE_SIMPSON (axis=-1) ----
    Number of runs: 20.
    
    RustyLab µs per call: 1937.38 µs.
    RustyLab ms per call: 1.94 ms.
    
    SciPy function µs per call: 13637.60 µs.
    SciPy function ms per call: 13.64 ms.
    
    RustyLab is 7.04x quicker.
    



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

    On average, RustyLab is 2.43x quicker than alternative module(s).
    RustyLab was slower in 10 out of 54 individual tests (18.5%).

