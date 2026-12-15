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
import scipy
import scipy.sparse as sp
import rustylab.integrate as rl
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
    Benchmark execution: 15 December 2026 (11:41:54) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []

def compare(label, rustylab_fn, scipy_fn, runs, value = lambda result: result, rtol = 1e-4, atol = 1e-8):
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
# ---- TEST PROBLEMS
#-----------------------------------------------------------------------------#
# Both libraries are given the same callbacks and tolerances, so only the solver differs.
final_state = lambda result: result.y[:, -1]

# Non-stiff: Lotka-Volterra predator-prey
def lotka_volterra(t, z, a, b, c, d):
    x, y = z
    return [a * x - b * x * y, -c * y + d * x * y]

LOTKA = dict(fun = lotka_volterra, t_span = (0.0, 15.0), y0 = [10.0, 5.0], args = (1.5, 1.0, 3.0, 1.0), rtol = 1e-8, atol = 1e-10)

# Stiff: Robertson's chemical kinetics, rate constants nine orders of magnitude apart
def robertson(t, y):
    y1, y2, y3 = y
    return [-0.04 * y1 + 1e4 * y2 * y3, 0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2**2, 3e7 * y2**2]

def robertson_jac(t, y):
    y1, y2, y3 = y
    return [[-0.04, 1e4 * y3, 1e4 * y2], [0.04, -1e4 * y3 - 6e7 * y2, -1e4 * y2], [0.0, 6e7 * y2, 0.0]]

ROBERTSON = dict(fun = robertson, t_span = (0.0, 1e5), y0 = [1.0, 0.0, 0.0], rtol = 1e-6, atol = 1e-10)

# Large and stiff: the 1-D heat equation on 200 interior nodes, a tridiagonal Jacobian
N = 200
h = 1.0 / (N + 1)

def heat(t, u):
    du = np.empty_like(u)
    du[0] = (u[1] - 2 * u[0]) / h**2
    du[-1] = (u[-2] - 2 * u[-1]) / h**2
    du[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2
    return du

HEAT = dict(fun = heat, t_span = (0.0, 0.1), y0 = np.sin(np.pi * np.linspace(h, 1 - h, N)), rtol = 1e-6, atol = 1e-9)
HEAT_SPARSITY = sp.diags([1, 1, 1], [-1, 0, 1], shape = (N, N))
```

    <positron-console-cell-26>:37: FutureWarning: Input has data type int64, but the output has been cast to float64.  In the future, the output data type will match the input. To avoid this warning, set the `dtype` parameter to `None` to have the output dtype match the input, or set it to the desired output data type.



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION SOLVE_IVP - NON-STIFF - LOTKA-VOLTERRA
#-----------------------------------------------------------------------------#
RUNS = 10

for method in ("RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"):
    compare(f"SOLVE_IVP ({method})",
            lambda: rl.solve_ivp(method = method, **LOTKA),
            lambda: sc.solve_ivp(method = method, **LOTKA),
            RUNS, final_state)
```

    ---- SOLVE_IVP (RK23) ----
    Number of runs: 10.
    
    RustyLab µs per call: 75949.98 µs.
    RustyLab ms per call: 75.95 ms.
    
    SciPy function µs per call: 123751.73 µs.
    SciPy function ms per call: 123.75 ms.
    
    RustyLab is 1.63x quicker.
    
    ---- SOLVE_IVP (RK45) ----
    Number of runs: 10.
    
    RustyLab µs per call: 9898.34 µs.
    RustyLab ms per call: 9.90 ms.
    
    SciPy function µs per call: 12732.79 µs.
    SciPy function ms per call: 12.73 ms.
    
    RustyLab is 1.29x quicker.
    
    ---- SOLVE_IVP (DOP853) ----
    Number of runs: 10.
    
    RustyLab µs per call: 6291.70 µs.
    RustyLab ms per call: 6.29 ms.
    
    SciPy function µs per call: 7174.20 µs.
    SciPy function ms per call: 7.17 ms.
    
    RustyLab is 1.14x quicker.
    
    ---- SOLVE_IVP (Radau) ----
    Number of runs: 10.
    
    RustyLab µs per call: 47568.82 µs.
    RustyLab ms per call: 47.57 ms.
    
    SciPy function µs per call: 187668.33 µs.
    SciPy function ms per call: 187.67 ms.
    
    RustyLab is 3.95x quicker.
    
    ---- SOLVE_IVP (BDF) ----
    Number of runs: 10.
    
    RustyLab µs per call: 16522.30 µs.
    RustyLab ms per call: 16.52 ms.
    
    SciPy function µs per call: 97714.89 µs.
    SciPy function ms per call: 97.71 ms.
    
    RustyLab is 5.91x quicker.
    
    ---- SOLVE_IVP (LSODA) ----
    Number of runs: 10.
    
    RustyLab µs per call: 4358.99 µs.
    RustyLab ms per call: 4.36 ms.
    
    SciPy function µs per call: 3502.38 µs.
    SciPy function ms per call: 3.50 ms.
    
    RustyLab is 0.80x slower.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION SOLVE_IVP - STIFF - ROBERTSON
#-----------------------------------------------------------------------------#
# With the Jacobian estimated by finite differences, and given analytically.
RUNS = 10

for method in ("Radau", "BDF", "LSODA"):
    for label, kwargs in (("finite differences", {}), ("analytic jac", dict(jac = robertson_jac))):
        compare(f"SOLVE_IVP ({method}, {label})",
                lambda: rl.solve_ivp(method = method, **kwargs, **ROBERTSON),
                lambda: sc.solve_ivp(method = method, **kwargs, **ROBERTSON),
                RUNS, final_state, rtol = 1e-3, atol = 1e-9)
```

    ---- SOLVE_IVP (Radau, finite differences) ----
    Number of runs: 10.
    
    RustyLab µs per call: 6053.67 µs.
    RustyLab ms per call: 6.05 ms.
    
    SciPy function µs per call: 23469.03 µs.
    SciPy function ms per call: 23.47 ms.
    
    RustyLab is 3.88x quicker.
    
    ---- SOLVE_IVP (Radau, analytic jac) ----
    Number of runs: 10.
    
    RustyLab µs per call: 5453.39 µs.
    RustyLab ms per call: 5.45 ms.
    
    SciPy function µs per call: 21770.92 µs.
    SciPy function ms per call: 21.77 ms.
    
    RustyLab is 3.99x quicker.
    
    ---- SOLVE_IVP (BDF, finite differences) ----
    Number of runs: 10.
    
    RustyLab µs per call: 3341.16 µs.
    RustyLab ms per call: 3.34 ms.
    
    SciPy function µs per call: 19277.22 µs.
    SciPy function ms per call: 19.28 ms.
    
    RustyLab is 5.77x quicker.
    
    ---- SOLVE_IVP (BDF, analytic jac) ----
    Number of runs: 10.
    
    RustyLab µs per call: 3373.66 µs.
    RustyLab ms per call: 3.37 ms.
    
    SciPy function µs per call: 18581.99 µs.
    SciPy function ms per call: 18.58 ms.
    
    RustyLab is 5.51x quicker.
    
    ---- SOLVE_IVP (LSODA, finite differences) ----
    Number of runs: 10.
    
    RustyLab µs per call: 2531.97 µs.
    RustyLab ms per call: 2.53 ms.
    
    SciPy function µs per call: 2782.99 µs.
    SciPy function ms per call: 2.78 ms.
    
    RustyLab is 1.10x quicker.
    
    ---- SOLVE_IVP (LSODA, analytic jac) ----
    Number of runs: 10.
    
    RustyLab µs per call: 2205.37 µs.
    RustyLab ms per call: 2.21 ms.
    
    SciPy function µs per call: 2563.72 µs.
    SciPy function ms per call: 2.56 ms.
    
    RustyLab is 1.16x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION SOLVE_IVP - LARGE STIFF SYSTEM - HEAT EQUATION, 200 NODES
#-----------------------------------------------------------------------------#
# A dense finite-difference Jacobian, the sparse path (jac_sparsity), and LSODA's banded path.
RUNS = 10

for method in ("Radau", "BDF"):
    for label, kwargs in (("dense", {}), ("jac_sparsity", dict(jac_sparsity = HEAT_SPARSITY))):
        compare(f"SOLVE_IVP ({method}, {label})",
                lambda: rl.solve_ivp(method = method, **kwargs, **HEAT),
                lambda: sc.solve_ivp(method = method, **kwargs, **HEAT),
                RUNS, final_state, rtol = 1e-3, atol = 1e-8)

compare("SOLVE_IVP (LSODA, lband = uband = 1)",
        lambda: rl.solve_ivp(method = "LSODA", lband = 1, uband = 1, **HEAT),
        lambda: sc.solve_ivp(method = "LSODA", lband = 1, uband = 1, **HEAT),
        RUNS, final_state, rtol = 1e-3, atol = 1e-8)
```

    ---- SOLVE_IVP (Radau, dense) ----
    Number of runs: 10.
    
    RustyLab µs per call: 8622.79 µs.
    RustyLab ms per call: 8.62 ms.
    
    SciPy function µs per call: 18501.71 µs.
    SciPy function ms per call: 18.50 ms.
    
    RustyLab is 2.15x quicker.
    
    ---- SOLVE_IVP (Radau, jac_sparsity) ----
    Number of runs: 10.
    
    RustyLab µs per call: 1636.76 µs.
    RustyLab ms per call: 1.64 ms.
    
    SciPy function µs per call: 5920.40 µs.
    SciPy function ms per call: 5.92 ms.
    
    RustyLab is 3.62x quicker.
    
    ---- SOLVE_IVP (BDF, dense) ----
    Number of runs: 10.
    
    RustyLab µs per call: 5682.86 µs.
    RustyLab ms per call: 5.68 ms.
    
    SciPy function µs per call: 4848.44 µs.
    SciPy function ms per call: 4.85 ms.
    
    RustyLab is 0.85x slower.
    
    ---- SOLVE_IVP (BDF, jac_sparsity) ----
    Number of runs: 10.
    
    RustyLab µs per call: 823.99 µs.
    RustyLab ms per call: 0.82 ms.
    
    SciPy function µs per call: 3596.44 µs.
    SciPy function ms per call: 3.60 ms.
    
    RustyLab is 4.36x quicker.
    
    ---- SOLVE_IVP (LSODA, lband = uband = 1) ----
    Number of runs: 10.
    
    RustyLab µs per call: 2508.29 µs.
    RustyLab ms per call: 2.51 ms.
    
    SciPy function µs per call: 761.94 µs.
    SciPy function ms per call: 0.76 ms.
    
    RustyLab is 0.30x slower.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION SOLVE_IVP - OUTPUT OPTIONS - LOTKA-VOLTERRA
#-----------------------------------------------------------------------------#
RUNS = 10
t_eval = np.linspace(0.0, 15.0, 1_000)

def prey_scarce(t, z, a, b, c, d):
    return z[0] - 1.0

def lotka_volterra_vectorized(t, z, a, b, c, d):
    x, y = z
    return np.array([a * x - b * x * y, -c * y + d * x * y])

compare("SOLVE_IVP (RK45, t_eval of 1,000 points)",
        lambda: rl.solve_ivp(method = "RK45", t_eval = t_eval, **LOTKA),
        lambda: sc.solve_ivp(method = "RK45", t_eval = t_eval, **LOTKA),
        RUNS, lambda result: result.y)

compare("SOLVE_IVP (DOP853, dense_output, evaluated at 1,000 points)",
        lambda: rl.solve_ivp(method = "DOP853", dense_output = True, **LOTKA).sol(t_eval),
        lambda: sc.solve_ivp(method = "DOP853", dense_output = True, **LOTKA).sol(t_eval),
        RUNS)

compare("SOLVE_IVP (RK45, events)",
        lambda: rl.solve_ivp(method = "RK45", events = prey_scarce, **LOTKA),
        lambda: sc.solve_ivp(method = "RK45", events = prey_scarce, **LOTKA),
        RUNS, lambda result: result.t_events[0])

compare("SOLVE_IVP (Radau, vectorized)",
        lambda: rl.solve_ivp(method = "Radau", **dict(LOTKA, fun = lotka_volterra_vectorized, vectorized = True)),
        lambda: sc.solve_ivp(method = "Radau", **dict(LOTKA, fun = lotka_volterra_vectorized, vectorized = True)),
        RUNS, final_state)
```

    ---- SOLVE_IVP (RK45, t_eval of 1,000 points) ----
    Number of runs: 10.
    
    RustyLab µs per call: 10483.20 µs.
    RustyLab ms per call: 10.48 ms.
    
    SciPy function µs per call: 18193.60 µs.
    SciPy function ms per call: 18.19 ms.
    
    RustyLab is 1.74x quicker.
    
    ---- SOLVE_IVP (DOP853, dense_output, evaluated at 1,000 points) ----
    Number of runs: 10.
    
    RustyLab µs per call: 7758.92 µs.
    RustyLab ms per call: 7.76 ms.
    
    SciPy function µs per call: 13715.47 µs.
    SciPy function ms per call: 13.72 ms.
    
    RustyLab is 1.77x quicker.
    
    ---- SOLVE_IVP (RK45, events) ----
    Number of runs: 10.
    
    RustyLab µs per call: 11349.62 µs.
    RustyLab ms per call: 11.35 ms.
    
    SciPy function µs per call: 18484.83 µs.
    SciPy function ms per call: 18.48 ms.
    
    RustyLab is 1.63x quicker.
    
    ---- SOLVE_IVP (Radau, vectorized) ----
    Number of runs: 10.
    
    RustyLab µs per call: 87336.29 µs.
    RustyLab ms per call: 87.34 ms.
    
    SciPy function µs per call: 244852.55 µs.
    SciPy function ms per call: 244.85 ms.
    
    RustyLab is 2.80x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- CLASSES RK45, DOP853, BDF - STEP LOOP
#-----------------------------------------------------------------------------#
# The OdeSolver classes driven one step at a time from Python, as a user writing their own
# loop would; the per-step overhead counts here, not just the integration.
RUNS = 10

def step_to_end(solver_class):
    solver = solver_class(lambda t, z: lotka_volterra(t, z, 1.5, 1.0, 3.0, 1.0), 0.0, np.array([10.0, 5.0]), 15.0, rtol = 1e-8, atol = 1e-10)
    while solver.status == "running":
        solver.step()
    return solver.y

for name in ("RK45", "DOP853", "BDF"):
    rl_class, sc_class = getattr(rl, name), getattr(sc, name)
    compare(f"{name} (step loop)", lambda: step_to_end(rl_class), lambda: step_to_end(sc_class), RUNS)
```

    ---- RK45 (step loop) ----
    Number of runs: 10.
    
    RustyLab µs per call: 11814.74 µs.
    RustyLab ms per call: 11.81 ms.
    
    SciPy function µs per call: 12476.15 µs.
    SciPy function ms per call: 12.48 ms.
    
    RustyLab is 1.06x quicker.
    
    ---- DOP853 (step loop) ----
    Number of runs: 10.
    
    RustyLab µs per call: 6480.51 µs.
    RustyLab ms per call: 6.48 ms.
    
    SciPy function µs per call: 7114.43 µs.
    SciPy function ms per call: 7.11 ms.
    
    RustyLab is 1.10x quicker.
    
    ---- BDF (step loop) ----
    Number of runs: 10.
    
    RustyLab µs per call: 17076.81 µs.
    RustyLab ms per call: 17.08 ms.
    
    SciPy function µs per call: 96273.79 µs.
    SciPy function ms per call: 96.27 ms.
    
    RustyLab is 5.64x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- FUNCTION SOLVE_BVP
#-----------------------------------------------------------------------------#
# Compared through the returned interpolant, as the two may refine the mesh differently.
RUNS = 20
x_plot = np.linspace(0.0, 1.0, 100)

# Bratu's problem, y'' + exp(y) = 0, y(0) = y(1) = 0
def bratu(x, y):
    return np.vstack((y[1], -np.exp(y[0])))

def bratu_bc(ya, yb):
    return np.array([ya[0], yb[0]])

x_bratu = np.linspace(0.0, 1.0, 5)
y_bratu = np.zeros((2, x_bratu.size))

compare("SOLVE_BVP (Bratu)",
        lambda: rl.solve_bvp(bratu, bratu_bc, x_bratu, y_bratu),
        lambda: sc.solve_bvp(bratu, bratu_bc, x_bratu, y_bratu),
        RUNS, lambda result: result.sol(x_plot)[0], rtol = 1e-3, atol = 1e-8)

# An eigenvalue problem: the unknown parameter k in y'' + k**2 y = 0
def eigen(x, y, p):
    return np.vstack((y[1], -p[0]**2 * y[0]))

def eigen_bc(ya, yb, p):
    return np.array([ya[0], yb[0], ya[1] - p[0]])

x_eigen = np.linspace(0.0, 1.0, 5)
y_eigen = np.zeros((2, x_eigen.size))
y_eigen[0, 1], y_eigen[0, 3] = 1.0, -1.0

compare("SOLVE_BVP (unknown parameter)",
        lambda: rl.solve_bvp(eigen, eigen_bc, x_eigen, y_eigen, p = [6]),
        lambda: sc.solve_bvp(eigen, eigen_bc, x_eigen, y_eigen, p = [6]),
        RUNS, lambda result: result.p, rtol = 1e-3, atol = 1e-8)

# A boundary layer of width 0.01 at x = 1, so the mesh must be refined to meet tol
EPS = 0.01

def layer(x, y):
    return np.vstack((y[1], y[1] / EPS))

def layer_bc(ya, yb):
    return np.array([ya[0], yb[0] - 1.0])

x_layer = np.linspace(0.0, 1.0, 11)
y_layer = np.vstack((x_layer, np.ones_like(x_layer)))

compare("SOLVE_BVP (boundary layer, tol=1e-6)",
        lambda: rl.solve_bvp(layer, layer_bc, x_layer, y_layer, tol = 1e-6, max_nodes = 100_000),
        lambda: sc.solve_bvp(layer, layer_bc, x_layer, y_layer, tol = 1e-6, max_nodes = 100_000),
        RUNS, lambda result: result.sol(x_plot)[0], rtol = 1e-3, atol = 1e-6)
```

    ---- SOLVE_BVP (Bratu) ----
    Number of runs: 20.
    
    RustyLab µs per call: 112.82 µs.
    RustyLab ms per call: 0.11 ms.
    
    SciPy function µs per call: 492.79 µs.
    SciPy function ms per call: 0.49 ms.
    
    RustyLab is 4.37x quicker.
    
    ---- SOLVE_BVP (unknown parameter) ----
    Number of runs: 20.
    
    RustyLab µs per call: 520.67 µs.
    RustyLab ms per call: 0.52 ms.
    
    SciPy function µs per call: 2272.35 µs.
    SciPy function ms per call: 2.27 ms.
    
    RustyLab is 4.36x quicker.
    
    ---- SOLVE_BVP (boundary layer, tol=1e-6) ----
    Number of runs: 20.
    
    RustyLab µs per call: 888.88 µs.
    RustyLab ms per call: 0.89 ms.
    
    SciPy function µs per call: 3651.79 µs.
    SciPy function ms per call: 3.65 ms.
    
    RustyLab is 4.11x quicker.
    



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

    On average, RustyLab is 2.20x quicker than alternative module(s).
    RustyLab was slower in 3 out of 27 individual tests (11.1%).

