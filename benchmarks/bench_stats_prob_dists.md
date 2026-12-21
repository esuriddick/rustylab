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
import rustylab.stats as rl
import scipy
import scipy.stats as sc
from rustylab import expr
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
print(f"Polars version: {pl.__version__}")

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
    Polars version: 1.44.2
    CPU: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics (16 logical cores available)
    Polars threads: 16
    RustyLab threads: 16
    Benchmark execution: 21 December 2026 (15:42:29) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- ALL DISTRIBUTIONS - SCALAR
#-----------------------------------------------------------------------------#
def args(*positional, **keyword):
    """The positional and keyword arguments of one call."""
    return positional, keyword

def same(*positional, **keyword):
    """The same arguments, for both RustyLab and SciPy."""
    return args(*positional, **keyword), args(*positional, **keyword)

SIZE = 100_000  # draws per `rvs` call

# distribution: {method: (RustyLab arguments, SciPy arguments)}
# SciPy's randint excludes `high`, RustyLab's includes it.
SCALAR_CASES = {
    "bernoulli": {
        "rvs":      same(0.5, size = SIZE),
        "pmf":      same(1, 0.1),
        "cdf":      same(1, 0.1),
        "sf":       same(0, 0.1),
        "ppf":      same(0.8125, 0.5),
        "isf":      same(0.8125, 0.5),
        "median":   same(0.725),
        "mean":     same(0.5),
        "var":      same(0.5),
        "std":      same(0.5),
        "interval": same(0.90, 0.75),
    },
    "beta": {
        "rvs":      same(2, 5, 1, 2, size = SIZE),
        "pdf":      same(0.5, 2, 3),
        "cdf":      same(0.5, 2, 3),
        "sf":       same(0.5, 2, 3),
        "ppf":      same(0.5, 2, 3),
        "isf":      same(0.5, 2, 3),
        "median":   same(2.0, 3.0),
        "mean":     same(2.0, 3.0),
        "var":      same(2.0, 3.0),
        "std":      same(2.0, 3.0),
        "interval": same(0.95, 2.0, 3.0),
    },
    "binom": {
        "rvs":      same(500, 0.5, size = SIZE),
        "pmf":      same(3, 20, 0.1),
        "cdf":      same(3, 20, 0.1),
        "sf":       same(3, 20, 0.1),
        "ppf":      same(0.8125, 5, 0.5),
        "isf":      same(0.8125, 5, 0.5),
        "median":   same(20, 0.725),
        "mean":     same(20, 0.5),
        "var":      same(20, 0.5),
        "std":      same(100, 0.5),
        "interval": same(0.90, 20, 0.75),
    },
    "cauchy": {
        "rvs":      same(0, 1, size = SIZE),
        "pdf":      same(1.0),
        "cdf":      same(1),
        "sf":       same(1),
        "ppf":      same(0.75),
        "isf":      same(0.75),
        "median":   same(0.0, 1.0),
        "mean":     same(0.0, 1.0),
        "var":      same(0.0, 1.0),
        "std":      same(0.0, 1.0),
        "interval": same(0.95, 0.0, 1.0),
    },
    "chi2": {
        "rvs":      same(2, 0, 1, size = SIZE),
        "pdf":      same(1, 2),
        "cdf":      same(2, 2),
        "sf":       same(2, 2),
        "ppf":      same(0.95, 4),
        "isf":      same(0.95, 4),
        "median":   same(4),
        "mean":     same(4),
        "var":      same(4),
        "std":      same(4),
        "interval": same(0.95, 10),
    },
    "expon": {
        "rvs":      same(0, 1, size = SIZE),
        "pdf":      same(7.5, 2.5, 4.0),
        "cdf":      same(7.5, 2.5, 4.0),
        "sf":       same(7.5, 2.5, 4.0),
        "ppf":      same(0.95, 2.5, 4.0),
        "isf":      same(0.95, 2.5, 4.0),
        "median":   same(2.5, 4.0),
        "mean":     same(2.5, 4.0),
        "var":      same(2.5, 4.0),
        "std":      same(2.5, 4.0),
        "interval": same(0.9, 2.5, 4.0),
    },
    "f": {
        "rvs":      same(5, 10, 0, 1, size = SIZE),
        "pdf":      same(1.2, 5, 10),
        "cdf":      same(1.2, 5, 10),
        "sf":       same(1.2, 5, 10),
        "ppf":      same(0.95, 5, 10),
        "isf":      same(0.95, 5, 10),
        "median":   same(5, 10),
        "mean":     same(5, 10),
        "var":      same(5, 10),
        "std":      same(5, 10),
        "interval": same(0.95, 5, 10),
    },
    "gamma": {
        "rvs":      same(3, 5, 1, size = SIZE),
        "pdf":      same(3, 4),
        "cdf":      same(3, 4),
        "sf":       same(3, 4),
        "ppf":      same(0.5, 2),
        "isf":      same(0.5, 2),
        "median":   same(4),
        "mean":     same(4),
        "var":      same(3.0, 1.0, 2.0),
        "std":      same(3.0, 1.0, 2.0),
        "interval": same(0.99, 10.0, 2.0, 1.0),
    },
    "norm": {
        "rvs":      same(0, 1, size = SIZE),
        "pdf":      same(1),
        "cdf":      same(1),
        "sf":       same(1),
        "ppf":      same(0.8413447460685429),
        "isf":      same(0.8413447460685429),
        "median":   same(2.0, 0.5),
        "mean":     same(2.0, 0.5),
        "var":      same(2.0, 0.5),
        "std":      same(2.0, 0.5),
        "interval": same(0.99, 5.0, 2.0),
    },
    "poisson": {
        "rvs":      same(10, size = SIZE),
        "pmf":      same(5, 4, 1),
        "cdf":      same(2, 1, 1),
        "sf":       same(2, 1, 1),
        "ppf":      same(0.5, 1, 2),
        "isf":      same(0.5, 1, 2),
        "median":   same(2),
        "mean":     same(2.5, 3),
        "var":      same(2.5, 3),
        "std":      same(2.5, 3),
        "interval": same(0.99, 2.0, 1),
    },
    "randint": {
        "rvs":      (args(10, 20, 5, size = SIZE), args(10, 21, 5, size = SIZE)),
        "pmf":      (args(3, 1, 5, 0),             args(3, 1, 6, 0)),
        "cdf":      (args(2, 0, 4),                args(2, 0, 5)),
        "sf":       (args(1, 0, 4),                args(1, 0, 5)),
        "ppf":      (args(0.9, 1, 6, loc = 10),    args(0.9, 1, 7, loc = 10)),
        "isf":      (args(0.9, 1, 6, loc = 10),    args(0.9, 1, 7, loc = 10)),
        "median":   (args(10, 20, loc = 5),        args(10, 21, loc = 5)),
        "mean":     (args(2, 4, loc = 10),         args(2, 5, loc = 10)),
        "var":      (args(2, 4),                   args(2, 5)),
        "std":      (args(2, 4),                   args(2, 5)),
        "interval": (args(0.90, 2, 6),             args(0.90, 2, 7)),
    },
    "t": {
        "rvs":      same(5, 2, 1, size = SIZE),
        "pdf":      same(-1.2345, 6789),
        "cdf":      same(-1.2345, 6789),
        "sf":       same(-1.2345, 6789),
        "ppf":      same(0.3331577611027119, 7.0, 5.0, 10.0),
        "isf":      same(0.3331577611027119, 7.0, 5.0, 10.0),
        "median":   same(10.0, 2.0, 3.0),
        "mean":     same(10.0, 2.0, 3.0),
        "var":      same(10.0, 2.0, 3.0),
        "std":      same(10.0, 2.0, 3.0),
        "interval": same(0.99, 5.0, 5.0, 2.0),
    },
    "uniform": {
        "rvs":      same(0, 1, size = SIZE),
        "pdf":      same(2.5, 5.5, 4),
        "cdf":      same(2, 0, 3),
        "sf":       same(2, 0, 3),
        "ppf":      same(0.75, 2.5, 4.0),
        "isf":      same(0.75, 2.5, 4.0),
        "median":   same(0.0, 3.0),
        "mean":     same(0.0, 3.0),
        "var":      same(0.0, 3.0),
        "std":      same(0.0, 3.0),
        "interval": same(0.99, 0.0, 3.0),
    },
}

RUNS = 100
print(f"Number of runs: {RUNS}.")

for dist, cases in SCALAR_CASES.items():
    rl_dist, sc_dist = getattr(rl, dist), getattr(sc, dist)

    for method, ((rl_args, rl_kwargs), (sc_args, sc_kwargs)) in cases.items():
        rl_func, sc_func = getattr(rl_dist, method), getattr(sc_dist, method)

        # Doubles as a correctness check (bar the random draws), and warms both functions before the first run.
        rl_out, sc_out = rl_func(*rl_args, **rl_kwargs), sc_func(*sc_args, **sc_kwargs)
        if method != "rvs":
            assert np.allclose(rl_out, sc_out, rtol = 1e-8, atol = 1e-300, equal_nan = True), (dist, method)

        rustylab_time_per_call = timeit(lambda: rl_func(*rl_args, **rl_kwargs), number = RUNS) / RUNS
        alt_func_time_per_call = timeit(lambda: sc_func(*sc_args, **sc_kwargs), number = RUNS) / RUNS

        print(f"---- {dist.upper()} {method.upper()} ----")

        print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
        print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

        print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
        print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

        ratio = alt_func_time_per_call / rustylab_time_per_call
        benchmark_results.append(ratio)
        print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 100.
    ---- BERNOULLI RVS ----
    
    RustyLab µs per call: 98.00 µs.
    RustyLab ms per call: 0.10 ms.
    
    SciPy function µs per call: 1321.13 µs.
    SciPy function ms per call: 1.32 ms.
    
    RustyLab is 13.48x quicker.
    
    ---- BERNOULLI PMF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.30 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 227.15x quicker.
    
    ---- BERNOULLI CDF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 11.75 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 145.64x quicker.
    
    ---- BERNOULLI SF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.63 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 256.41x quicker.
    
    ---- BERNOULLI PPF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.97 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 305.71x quicker.
    
    ---- BERNOULLI ISF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.29 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 288.58x quicker.
    
    ---- BERNOULLI MEDIAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 314.75x quicker.
    
    ---- BERNOULLI MEAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.10 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 230.30x quicker.
    
    ---- BERNOULLI VAR ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.26 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 220.54x quicker.
    
    ---- BERNOULLI STD ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.66 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 226.83x quicker.
    
    ---- BERNOULLI INTERVAL ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 49.32 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 493.23x quicker.
    
    ---- BETA RVS ----
    
    RustyLab µs per call: 544.55 µs.
    RustyLab ms per call: 0.54 ms.
    
    SciPy function µs per call: 5067.43 µs.
    SciPy function ms per call: 5.07 ms.
    
    RustyLab is 9.31x quicker.
    
    ---- BETA PDF ----
    
    RustyLab µs per call: 1.78 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.85 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 16.17x quicker.
    
    ---- BETA CDF ----
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.31 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 81.72x quicker.
    
    ---- BETA SF ----
    
    RustyLab µs per call: 0.23 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 28.91 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 126.25x quicker.
    
    ---- BETA PPF ----
    
    RustyLab µs per call: 0.60 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.42 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 45.32x quicker.
    
    ---- BETA ISF ----
    
    RustyLab µs per call: 0.61 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.21 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 48.12x quicker.
    
    ---- BETA MEDIAN ----
    
    RustyLab µs per call: 0.59 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.90 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 45.80x quicker.
    
    ---- BETA MEAN ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 36.02 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 463.84x quicker.
    
    ---- BETA VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.23 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 334.81x quicker.
    
    ---- BETA STD ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.96 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 378.66x quicker.
    
    ---- BETA INTERVAL ----
    
    RustyLab µs per call: 1.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 59.01 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 43.71x quicker.
    
    ---- BINOM RVS ----
    
    RustyLab µs per call: 593.03 µs.
    RustyLab ms per call: 0.59 ms.
    
    SciPy function µs per call: 3584.87 µs.
    SciPy function ms per call: 3.58 ms.
    
    RustyLab is 6.05x quicker.
    
    ---- BINOM PMF ----
    
    RustyLab µs per call: 0.15 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.79 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 153.06x quicker.
    
    ---- BINOM CDF ----
    
    RustyLab µs per call: 0.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.86 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 77.46x quicker.
    
    ---- BINOM SF ----
    
    RustyLab µs per call: 1.36 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.24 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 15.64x quicker.
    
    ---- BINOM PPF ----
    
    RustyLab µs per call: 0.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.56 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 74.78x quicker.
    
    ---- BINOM ISF ----
    
    RustyLab µs per call: 0.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.48 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 74.23x quicker.
    
    ---- BINOM MEDIAN ----
    
    RustyLab µs per call: 3.90 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.90 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 6.39x quicker.
    
    ---- BINOM MEAN ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.41 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 227.68x quicker.
    
    ---- BINOM VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.25 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 217.63x quicker.
    
    ---- BINOM STD ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.46 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 227.53x quicker.
    
    ---- BINOM INTERVAL ----
    
    RustyLab µs per call: 6.16 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 53.70 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 8.72x quicker.
    
    ---- CAUCHY RVS ----
    
    RustyLab µs per call: 210.87 µs.
    RustyLab ms per call: 0.21 ms.
    
    SciPy function µs per call: 2037.45 µs.
    SciPy function ms per call: 2.04 ms.
    
    RustyLab is 9.66x quicker.
    
    ---- CAUCHY PDF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.18 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 291.40x quicker.
    
    ---- CAUCHY CDF ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.43 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 222.99x quicker.
    
    ---- CAUCHY SF ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.89 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 223.92x quicker.
    
    ---- CAUCHY PPF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.81 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 379.72x quicker.
    
    ---- CAUCHY ISF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.47 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 347.36x quicker.
    
    ---- CAUCHY MEDIAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.38 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 362.24x quicker.
    
    ---- CAUCHY MEAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.44 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 204.48x quicker.
    
    ---- CAUCHY VAR ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.59 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 204.87x quicker.
    
    ---- CAUCHY STD ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.36 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 207.98x quicker.
    
    ---- CAUCHY INTERVAL ----
    
    RustyLab µs per call: 0.17 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 55.02 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 321.94x quicker.
    
    ---- CHI2 RVS ----
    
    RustyLab µs per call: 135.06 µs.
    RustyLab ms per call: 0.14 ms.
    
    SciPy function µs per call: 894.26 µs.
    SciPy function ms per call: 0.89 ms.
    
    RustyLab is 6.62x quicker.
    
    ---- CHI2 PDF ----
    
    RustyLab µs per call: 0.43 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.65 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 57.96x quicker.
    
    ---- CHI2 CDF ----
    
    RustyLab µs per call: 0.33 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.22 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 58.35x quicker.
    
    ---- CHI2 SF ----
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.13 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 56.89x quicker.
    
    ---- CHI2 PPF ----
    
    RustyLab µs per call: 0.97 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.05 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 26.90x quicker.
    
    ---- CHI2 ISF ----
    
    RustyLab µs per call: 1.04 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.31 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 24.37x quicker.
    
    ---- CHI2 MEDIAN ----
    
    RustyLab µs per call: 0.93 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.43 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 28.34x quicker.
    
    ---- CHI2 MEAN ----
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 17.03 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 198.10x quicker.
    
    ---- CHI2 VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.80 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 205.95x quicker.
    
    ---- CHI2 STD ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 16.63 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 209.85x quicker.
    
    ---- CHI2 INTERVAL ----
    
    RustyLab µs per call: 2.04 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 56.42 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 27.64x quicker.
    
    ---- EXPON RVS ----
    
    RustyLab µs per call: 119.73 µs.
    RustyLab ms per call: 0.12 ms.
    
    SciPy function µs per call: 828.26 µs.
    SciPy function ms per call: 0.83 ms.
    
    RustyLab is 6.92x quicker.
    
    ---- EXPON PDF ----
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.04 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 290.37x quicker.
    
    ---- EXPON CDF ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 19.22 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 199.46x quicker.
    
    ---- EXPON SF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 29.14 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 345.91x quicker.
    
    ---- EXPON PPF ----
    
    RustyLab µs per call: 0.35 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 35.95 µs.
    SciPy function ms per call: 0.04 ms.
    
    RustyLab is 103.71x quicker.
    
    ---- EXPON ISF ----
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.78 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 78.51x quicker.
    
    ---- EXPON MEDIAN ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.91 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 320.81x quicker.
    
    ---- EXPON MEAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.36 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 194.71x quicker.
    
    ---- EXPON VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 13.99 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 182.07x quicker.
    
    ---- EXPON STD ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.40 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 211.08x quicker.
    
    ---- EXPON INTERVAL ----
    
    RustyLab µs per call: 0.64 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 54.92 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 86.43x quicker.
    
    ---- F RVS ----
    
    RustyLab µs per call: 489.20 µs.
    RustyLab ms per call: 0.49 ms.
    
    SciPy function µs per call: 5055.12 µs.
    SciPy function ms per call: 5.06 ms.
    
    RustyLab is 10.33x quicker.
    
    ---- F PDF ----
    
    RustyLab µs per call: 1.93 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.00 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 16.57x quicker.
    
    ---- F CDF ----
    
    RustyLab µs per call: 0.49 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.12 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 47.58x quicker.
    
    ---- F SF ----
    
    RustyLab µs per call: 0.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.94 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 47.49x quicker.
    
    ---- F PPF ----
    
    RustyLab µs per call: 1.55 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 30.26 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 19.58x quicker.
    
    ---- F ISF ----
    
    RustyLab µs per call: 1.03 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.57 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 26.74x quicker.
    
    ---- F MEDIAN ----
    
    RustyLab µs per call: 1.46 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 27.72 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 18.94x quicker.
    
    ---- F MEAN ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 69.42 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 704.24x quicker.
    
    ---- F VAR ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 68.75 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 686.19x quicker.
    
    ---- F STD ----
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 69.32 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 582.90x quicker.
    
    ---- F INTERVAL ----
    
    RustyLab µs per call: 2.76 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 60.01 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 21.73x quicker.
    
    ---- GAMMA RVS ----
    
    RustyLab µs per call: 191.26 µs.
    RustyLab ms per call: 0.19 ms.
    
    SciPy function µs per call: 2438.51 µs.
    SciPy function ms per call: 2.44 ms.
    
    RustyLab is 12.75x quicker.
    
    ---- GAMMA PDF ----
    
    RustyLab µs per call: 0.43 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.05 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 56.18x quicker.
    
    ---- GAMMA CDF ----
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.35 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 62.76x quicker.
    
    ---- GAMMA SF ----
    
    RustyLab µs per call: 0.34 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.29 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 63.42x quicker.
    
    ---- GAMMA PPF ----
    
    RustyLab µs per call: 0.93 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 47.96 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 51.60x quicker.
    
    ---- GAMMA ISF ----
    
    RustyLab µs per call: 0.93 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.14 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 27.02x quicker.
    
    ---- GAMMA MEDIAN ----
    
    RustyLab µs per call: 0.97 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.97 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 25.81x quicker.
    
    ---- GAMMA MEAN ----
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 15.33 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 179.64x quicker.
    
    ---- GAMMA VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.97 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 195.60x quicker.
    
    ---- GAMMA STD ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.72 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 185.77x quicker.
    
    ---- GAMMA INTERVAL ----
    
    RustyLab µs per call: 2.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 51.41 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 23.99x quicker.
    
    ---- NORM RVS ----
    
    RustyLab µs per call: 81.85 µs.
    RustyLab ms per call: 0.08 ms.
    
    SciPy function µs per call: 1200.98 µs.
    SciPy function ms per call: 1.20 ms.
    
    RustyLab is 14.67x quicker.
    
    ---- NORM PDF ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 20.24 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 198.69x quicker.
    
    ---- NORM CDF ----
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.95 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 92.22x quicker.
    
    ---- NORM SF ----
    
    RustyLab µs per call: 0.20 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.63 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 91.95x quicker.
    
    ---- NORM PPF ----
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.56 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 193.38x quicker.
    
    ---- NORM ISF ----
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.43 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 190.78x quicker.
    
    ---- NORM MEDIAN ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.15 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 326.04x quicker.
    
    ---- NORM MEAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.35 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 194.33x quicker.
    
    ---- NORM VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.20 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 188.46x quicker.
    
    ---- NORM STD ----
    
    RustyLab µs per call: 0.10 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.32 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 146.65x quicker.
    
    ---- NORM INTERVAL ----
    
    RustyLab µs per call: 0.52 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 54.05 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 104.89x quicker.
    
    ---- POISSON RVS ----
    
    RustyLab µs per call: 485.88 µs.
    RustyLab ms per call: 0.49 ms.
    
    SciPy function µs per call: 4706.34 µs.
    SciPy function ms per call: 4.71 ms.
    
    RustyLab is 9.69x quicker.
    
    ---- POISSON PMF ----
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.86 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 190.22x quicker.
    
    ---- POISSON CDF ----
    
    RustyLab µs per call: 0.32 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 21.30 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 65.87x quicker.
    
    ---- POISSON SF ----
    
    RustyLab µs per call: 0.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.73 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 59.73x quicker.
    
    ---- POISSON PPF ----
    
    RustyLab µs per call: 1.71 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.78 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.06x quicker.
    
    ---- POISSON ISF ----
    
    RustyLab µs per call: 1.70 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.90 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 15.21x quicker.
    
    ---- POISSON MEDIAN ----
    
    RustyLab µs per call: 1.45 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.15 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 17.98x quicker.
    
    ---- POISSON MEAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.92 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 463.20x quicker.
    
    ---- POISSON VAR ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.17 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 454.76x quicker.
    
    ---- POISSON STD ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.97 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 466.43x quicker.
    
    ---- POISSON INTERVAL ----
    
    RustyLab µs per call: 2.84 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 57.40 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 20.19x quicker.
    
    ---- RANDINT RVS ----
    
    RustyLab µs per call: 63.77 µs.
    RustyLab ms per call: 0.06 ms.
    
    SciPy function µs per call: 723.48 µs.
    SciPy function ms per call: 0.72 ms.
    
    RustyLab is 11.35x quicker.
    
    ---- RANDINT PMF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.85 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 275.74x quicker.
    
    ---- RANDINT CDF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 26.46 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 341.63x quicker.
    
    ---- RANDINT SF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.60 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 313.66x quicker.
    
    ---- RANDINT PPF ----
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.23 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 234.48x quicker.
    
    ---- RANDINT ISF ----
    
    RustyLab µs per call: 0.14 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 33.90 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 250.83x quicker.
    
    ---- RANDINT MEDIAN ----
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 32.06 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 260.58x quicker.
    
    ---- RANDINT MEAN ----
    
    RustyLab µs per call: 0.13 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 23.76 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 188.36x quicker.
    
    ---- RANDINT VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.61 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 295.02x quicker.
    
    ---- RANDINT STD ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.46 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 304.24x quicker.
    
    ---- RANDINT INTERVAL ----
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 67.02 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 628.67x quicker.
    
    ---- T RVS ----
    
    RustyLab µs per call: 204.17 µs.
    RustyLab ms per call: 0.20 ms.
    
    SciPy function µs per call: 3781.92 µs.
    SciPy function ms per call: 3.78 ms.
    
    RustyLab is 18.52x quicker.
    
    ---- T PDF ----
    
    RustyLab µs per call: 1.42 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 58.76 µs.
    SciPy function ms per call: 0.06 ms.
    
    RustyLab is 41.27x quicker.
    
    ---- T CDF ----
    
    RustyLab µs per call: 0.44 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.78 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 51.87x quicker.
    
    ---- T SF ----
    
    RustyLab µs per call: 0.48 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 22.56 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 47.36x quicker.
    
    ---- T PPF ----
    
    RustyLab µs per call: 1.46 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.66 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 16.89x quicker.
    
    ---- T ISF ----
    
    RustyLab µs per call: 1.46 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.80 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 17.00x quicker.
    
    ---- T MEDIAN ----
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.46 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 202.09x quicker.
    
    ---- T MEAN ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 74.92 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 933.53x quicker.
    
    ---- T VAR ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 74.43 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 905.99x quicker.
    
    ---- T STD ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 74.03 µs.
    SciPy function ms per call: 0.07 ms.
    
    RustyLab is 928.26x quicker.
    
    ---- T INTERVAL ----
    
    RustyLab µs per call: 9.64 µs.
    RustyLab ms per call: 0.01 ms.
    
    SciPy function µs per call: 52.25 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 5.42x quicker.
    
    ---- UNIFORM RVS ----
    
    RustyLab µs per call: 75.06 µs.
    RustyLab ms per call: 0.08 ms.
    
    SciPy function µs per call: 410.87 µs.
    SciPy function ms per call: 0.41 ms.
    
    RustyLab is 5.47x quicker.
    
    ---- UNIFORM PDF ----
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 9.55 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 101.38x quicker.
    
    ---- UNIFORM CDF ----
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.88 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 178.79x quicker.
    
    ---- UNIFORM SF ----
    
    RustyLab µs per call: 0.12 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 18.75 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 159.28x quicker.
    
    ---- UNIFORM PPF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 24.94 µs.
    SciPy function ms per call: 0.02 ms.
    
    RustyLab is 305.83x quicker.
    
    ---- UNIFORM ISF ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.71 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 308.03x quicker.
    
    ---- UNIFORM MEDIAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 25.04 µs.
    SciPy function ms per call: 0.03 ms.
    
    RustyLab is 334.53x quicker.
    
    ---- UNIFORM MEAN ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.50 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 198.52x quicker.
    
    ---- UNIFORM VAR ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.50 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 201.63x quicker.
    
    ---- UNIFORM STD ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 14.40 µs.
    SciPy function ms per call: 0.01 ms.
    
    RustyLab is 197.67x quicker.
    
    ---- UNIFORM INTERVAL ----
    
    RustyLab µs per call: 0.11 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 53.81 µs.
    SciPy function ms per call: 0.05 ms.
    
    RustyLab is 479.98x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- ALL DISTRIBUTIONS - PL.SERIES - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
n = 1_000_000
rng = np.random.default_rng(0)
data = pl.DataFrame({
    "u": rng.uniform(0.01, 0.99, n),     # scaled below into each continuous support
    "q": rng.uniform(0.001, 0.999, n),   # probabilities, for ppf and isf
    "k": rng.integers(0, 20, n),         # counts, for the discrete distributions
})

# distribution: (RustyLab parameters, SciPy parameters, column for pdf/pmf/cdf/sf)
# SciPy's randint excludes `high`, RustyLab's includes it.
DISTRIBUTIONS = {
    "bernoulli": ((0.3,),      (0.3,),      pl.col("k")),
    "beta":      ((2.0, 5.0),  (2.0, 5.0),  pl.col("u")),
    "binom":     ((20, 0.4),   (20, 0.4),   pl.col("k")),
    "cauchy":    ((),          (),          pl.col("u") * 10.0 - 5.0),
    "chi2":      ((4.0,),      (4.0,),      pl.col("u") * 10.0),
    "expon":     ((),          (),          pl.col("u") * 5.0),
    "f":         ((5.0, 10.0), (5.0, 10.0), pl.col("u") * 5.0),
    "gamma":     ((2.5,),      (2.5,),      pl.col("u") * 10.0),
    "norm":      ((),          (),          pl.col("u") * 6.0 - 3.0),
    "poisson":   ((4.0,),      (4.0,),      pl.col("k")),
    "randint":   ((0, 19),     (0, 20),     pl.col("k")),
    "t":         ((5.0,),      (5.0,),      pl.col("u") * 6.0 - 3.0),
    "uniform":   ((),          (),          pl.col("u")),
}
DISCRETE = {"bernoulli", "binom", "poisson", "randint"}

RUNS = 10
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for dist, (rl_params, sc_params, column) in DISTRIBUTIONS.items():
    rl_dist, sc_dist = getattr(rl, dist), getattr(sc, dist)
    frame = data.with_columns(column.alias("x"))
    density = "pmf" if dist in DISCRETE else "pdf"

    for method, argument in ((density, "x"), ("cdf", "x"), ("sf", "x"), ("ppf", "q"), ("isf", "q")):
        rl_func, sc_func = getattr(rl_dist, method), getattr(sc_dist, method)

        # Hoisted out of the timing: converting the column would otherwise dominate it.
        series = frame[argument]
        values = series.to_numpy()

        # Doubles as a correctness check, and warms both functions before the first run.
        assert np.allclose(rl_func(series, *rl_params).to_numpy(), sc_func(values, *sc_params), rtol = 1e-8, atol = 1e-300, equal_nan = True), (dist, method)

        rustylab_time_per_call = timeit(lambda: rl_func(series, *rl_params), number = RUNS) / RUNS
        alt_func_time_per_call = timeit(lambda: sc_func(values, *sc_params), number = RUNS) / RUNS

        print(f"---- {dist.upper()} {method.upper()} ----")

        print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
        print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

        print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
        print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

        ratio = alt_func_time_per_call / rustylab_time_per_call
        benchmark_results.append(ratio)
        print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 10. Rows per call: 1,000,000.
    ---- BERNOULLI PMF ----
    
    RustyLab µs per call: 1087.01 µs.
    RustyLab ms per call: 1.09 ms.
    
    SciPy function µs per call: 12973.95 µs.
    SciPy function ms per call: 12.97 ms.
    
    RustyLab is 11.94x quicker.
    
    ---- BERNOULLI CDF ----
    
    RustyLab µs per call: 698.31 µs.
    RustyLab ms per call: 0.70 ms.
    
    SciPy function µs per call: 10755.60 µs.
    SciPy function ms per call: 10.76 ms.
    
    RustyLab is 15.40x quicker.
    
    ---- BERNOULLI SF ----
    
    RustyLab µs per call: 729.21 µs.
    RustyLab ms per call: 0.73 ms.
    
    SciPy function µs per call: 8775.16 µs.
    SciPy function ms per call: 8.78 ms.
    
    RustyLab is 12.03x quicker.
    
    ---- BERNOULLI PPF ----
    
    RustyLab µs per call: 1238.23 µs.
    RustyLab ms per call: 1.24 ms.
    
    SciPy function µs per call: 66528.82 µs.
    SciPy function ms per call: 66.53 ms.
    
    RustyLab is 53.73x quicker.
    
    ---- BERNOULLI ISF ----
    
    RustyLab µs per call: 965.82 µs.
    RustyLab ms per call: 0.97 ms.
    
    SciPy function µs per call: 64770.40 µs.
    SciPy function ms per call: 64.77 ms.
    
    RustyLab is 67.06x quicker.
    
    ---- BETA PDF ----
    
    RustyLab µs per call: 147719.44 µs.
    RustyLab ms per call: 147.72 ms.
    
    SciPy function µs per call: 69742.64 µs.
    SciPy function ms per call: 69.74 ms.
    
    RustyLab is 0.47x slower.
    
    ---- BETA CDF ----
    
    RustyLab µs per call: 40374.25 µs.
    RustyLab ms per call: 40.37 ms.
    
    SciPy function µs per call: 41724.27 µs.
    SciPy function ms per call: 41.72 ms.
    
    RustyLab is 1.03x quicker.
    
    ---- BETA SF ----
    
    RustyLab µs per call: 40072.22 µs.
    RustyLab ms per call: 40.07 ms.
    
    SciPy function µs per call: 548255.96 µs.
    SciPy function ms per call: 548.26 ms.
    
    RustyLab is 13.68x quicker.
    
    ---- BETA PPF ----
    
    RustyLab µs per call: 60637.10 µs.
    RustyLab ms per call: 60.64 ms.
    
    SciPy function µs per call: 529215.30 µs.
    SciPy function ms per call: 529.22 ms.
    
    RustyLab is 8.73x quicker.
    
    ---- BETA ISF ----
    
    RustyLab µs per call: 60299.58 µs.
    RustyLab ms per call: 60.30 ms.
    
    SciPy function µs per call: 534852.96 µs.
    SciPy function ms per call: 534.85 ms.
    
    RustyLab is 8.87x quicker.
    
    ---- BINOM PMF ----
    
    RustyLab µs per call: 7412.31 µs.
    RustyLab ms per call: 7.41 ms.
    
    SciPy function µs per call: 78928.40 µs.
    SciPy function ms per call: 78.93 ms.
    
    RustyLab is 10.65x quicker.
    
    ---- BINOM CDF ----
    
    RustyLab µs per call: 69735.53 µs.
    RustyLab ms per call: 69.74 ms.
    
    SciPy function µs per call: 53453.01 µs.
    SciPy function ms per call: 53.45 ms.
    
    RustyLab is 0.77x slower.
    
    ---- BINOM SF ----
    
    RustyLab µs per call: 75807.76 µs.
    RustyLab ms per call: 75.81 ms.
    
    SciPy function µs per call: 53632.06 µs.
    SciPy function ms per call: 53.63 ms.
    
    RustyLab is 0.71x slower.
    
    ---- BINOM PPF ----
    
    RustyLab µs per call: 241545.15 µs.
    RustyLab ms per call: 241.55 ms.
    
    SciPy function µs per call: 281236.67 µs.
    SciPy function ms per call: 281.24 ms.
    
    RustyLab is 1.16x quicker.
    
    ---- BINOM ISF ----
    
    RustyLab µs per call: 386094.72 µs.
    RustyLab ms per call: 386.09 ms.
    
    SciPy function µs per call: 284622.76 µs.
    SciPy function ms per call: 284.62 ms.
    
    RustyLab is 0.74x slower.
    
    ---- CAUCHY PDF ----
    
    RustyLab µs per call: 929.36 µs.
    RustyLab ms per call: 0.93 ms.
    
    SciPy function µs per call: 14405.79 µs.
    SciPy function ms per call: 14.41 ms.
    
    RustyLab is 15.50x quicker.
    
    ---- CAUCHY CDF ----
    
    RustyLab µs per call: 2373.22 µs.
    RustyLab ms per call: 2.37 ms.
    
    SciPy function µs per call: 16639.37 µs.
    SciPy function ms per call: 16.64 ms.
    
    RustyLab is 7.01x quicker.
    
    ---- CAUCHY SF ----
    
    RustyLab µs per call: 2162.00 µs.
    RustyLab ms per call: 2.16 ms.
    
    SciPy function µs per call: 15214.44 µs.
    SciPy function ms per call: 15.21 ms.
    
    RustyLab is 7.04x quicker.
    
    ---- CAUCHY PPF ----
    
    RustyLab µs per call: 2033.19 µs.
    RustyLab ms per call: 2.03 ms.
    
    SciPy function µs per call: 31985.80 µs.
    SciPy function ms per call: 31.99 ms.
    
    RustyLab is 15.73x quicker.
    
    ---- CAUCHY ISF ----
    
    RustyLab µs per call: 2583.50 µs.
    RustyLab ms per call: 2.58 ms.
    
    SciPy function µs per call: 31599.13 µs.
    SciPy function ms per call: 31.60 ms.
    
    RustyLab is 12.23x quicker.
    
    ---- CHI2 PDF ----
    
    RustyLab µs per call: 29303.40 µs.
    RustyLab ms per call: 29.30 ms.
    
    SciPy function µs per call: 25830.62 µs.
    SciPy function ms per call: 25.83 ms.
    
    RustyLab is 0.88x slower.
    
    ---- CHI2 CDF ----
    
    RustyLab µs per call: 20139.96 µs.
    RustyLab ms per call: 20.14 ms.
    
    SciPy function µs per call: 54629.52 µs.
    SciPy function ms per call: 54.63 ms.
    
    RustyLab is 2.71x quicker.
    
    ---- CHI2 SF ----
    
    RustyLab µs per call: 20698.71 µs.
    RustyLab ms per call: 20.70 ms.
    
    SciPy function µs per call: 53823.25 µs.
    SciPy function ms per call: 53.82 ms.
    
    RustyLab is 2.60x quicker.
    
    ---- CHI2 PPF ----
    
    RustyLab µs per call: 80073.81 µs.
    RustyLab ms per call: 80.07 ms.
    
    SciPy function µs per call: 270760.81 µs.
    SciPy function ms per call: 270.76 ms.
    
    RustyLab is 3.38x quicker.
    
    ---- CHI2 ISF ----
    
    RustyLab µs per call: 76865.40 µs.
    RustyLab ms per call: 76.87 ms.
    
    SciPy function µs per call: 267827.40 µs.
    SciPy function ms per call: 267.83 ms.
    
    RustyLab is 3.48x quicker.
    
    ---- EXPON PDF ----
    
    RustyLab µs per call: 1252.51 µs.
    RustyLab ms per call: 1.25 ms.
    
    SciPy function µs per call: 13735.44 µs.
    SciPy function ms per call: 13.74 ms.
    
    RustyLab is 10.97x quicker.
    
    ---- EXPON CDF ----
    
    RustyLab µs per call: 1747.99 µs.
    RustyLab ms per call: 1.75 ms.
    
    SciPy function µs per call: 20094.89 µs.
    SciPy function ms per call: 20.09 ms.
    
    RustyLab is 11.50x quicker.
    
    ---- EXPON SF ----
    
    RustyLab µs per call: 1099.19 µs.
    RustyLab ms per call: 1.10 ms.
    
    SciPy function µs per call: 14333.09 µs.
    SciPy function ms per call: 14.33 ms.
    
    RustyLab is 13.04x quicker.
    
    ---- EXPON PPF ----
    
    RustyLab µs per call: 21463.38 µs.
    RustyLab ms per call: 21.46 ms.
    
    SciPy function µs per call: 22810.52 µs.
    SciPy function ms per call: 22.81 ms.
    
    RustyLab is 1.06x quicker.
    
    ---- EXPON ISF ----
    
    RustyLab µs per call: 21949.13 µs.
    RustyLab ms per call: 21.95 ms.
    
    SciPy function µs per call: 15977.70 µs.
    SciPy function ms per call: 15.98 ms.
    
    RustyLab is 0.73x slower.
    
    ---- F PDF ----
    
    RustyLab µs per call: 152281.42 µs.
    RustyLab ms per call: 152.28 ms.
    
    SciPy function µs per call: 64544.48 µs.
    SciPy function ms per call: 64.54 ms.
    
    RustyLab is 0.42x slower.
    
    ---- F CDF ----
    
    RustyLab µs per call: 33942.56 µs.
    RustyLab ms per call: 33.94 ms.
    
    SciPy function µs per call: 267371.53 µs.
    SciPy function ms per call: 267.37 ms.
    
    RustyLab is 7.88x quicker.
    
    ---- F SF ----
    
    RustyLab µs per call: 32447.46 µs.
    RustyLab ms per call: 32.45 ms.
    
    SciPy function µs per call: 270484.58 µs.
    SciPy function ms per call: 270.48 ms.
    
    RustyLab is 8.34x quicker.
    
    ---- F PPF ----
    
    RustyLab µs per call: 161410.85 µs.
    RustyLab ms per call: 161.41 ms.
    
    SciPy function µs per call: 928693.79 µs.
    SciPy function ms per call: 928.69 ms.
    
    RustyLab is 5.75x quicker.
    
    ---- F ISF ----
    
    RustyLab µs per call: 158946.25 µs.
    RustyLab ms per call: 158.95 ms.
    
    SciPy function µs per call: 927419.69 µs.
    SciPy function ms per call: 927.42 ms.
    
    RustyLab is 5.83x quicker.
    
    ---- GAMMA PDF ----
    
    RustyLab µs per call: 26186.59 µs.
    RustyLab ms per call: 26.19 ms.
    
    SciPy function µs per call: 23297.22 µs.
    SciPy function ms per call: 23.30 ms.
    
    RustyLab is 0.89x slower.
    
    ---- GAMMA CDF ----
    
    RustyLab µs per call: 25190.30 µs.
    RustyLab ms per call: 25.19 ms.
    
    SciPy function µs per call: 91700.23 µs.
    SciPy function ms per call: 91.70 ms.
    
    RustyLab is 3.64x quicker.
    
    ---- GAMMA SF ----
    
    RustyLab µs per call: 26052.21 µs.
    RustyLab ms per call: 26.05 ms.
    
    SciPy function µs per call: 90197.40 µs.
    SciPy function ms per call: 90.20 ms.
    
    RustyLab is 3.46x quicker.
    
    ---- GAMMA PPF ----
    
    RustyLab µs per call: 87534.63 µs.
    RustyLab ms per call: 87.53 ms.
    
    SciPy function µs per call: 349897.61 µs.
    SciPy function ms per call: 349.90 ms.
    
    RustyLab is 4.00x quicker.
    
    ---- GAMMA ISF ----
    
    RustyLab µs per call: 87435.24 µs.
    RustyLab ms per call: 87.44 ms.
    
    SciPy function µs per call: 350159.75 µs.
    SciPy function ms per call: 350.16 ms.
    
    RustyLab is 4.00x quicker.
    
    ---- NORM PDF ----
    
    RustyLab µs per call: 1469.92 µs.
    RustyLab ms per call: 1.47 ms.
    
    SciPy function µs per call: 14435.12 µs.
    SciPy function ms per call: 14.44 ms.
    
    RustyLab is 9.82x quicker.
    
    ---- NORM CDF ----
    
    RustyLab µs per call: 9934.77 µs.
    RustyLab ms per call: 9.93 ms.
    
    SciPy function µs per call: 25608.00 µs.
    SciPy function ms per call: 25.61 ms.
    
    RustyLab is 2.58x quicker.
    
    ---- NORM SF ----
    
    RustyLab µs per call: 10208.66 µs.
    RustyLab ms per call: 10.21 ms.
    
    SciPy function µs per call: 27117.09 µs.
    SciPy function ms per call: 27.12 ms.
    
    RustyLab is 2.66x quicker.
    
    ---- NORM PPF ----
    
    RustyLab µs per call: 8604.43 µs.
    RustyLab ms per call: 8.60 ms.
    
    SciPy function µs per call: 26280.33 µs.
    SciPy function ms per call: 26.28 ms.
    
    RustyLab is 3.05x quicker.
    
    ---- NORM ISF ----
    
    RustyLab µs per call: 8956.80 µs.
    RustyLab ms per call: 8.96 ms.
    
    SciPy function µs per call: 25966.48 µs.
    SciPy function ms per call: 25.97 ms.
    
    RustyLab is 2.90x quicker.
    
    ---- POISSON PMF ----
    
    RustyLab µs per call: 2623.95 µs.
    RustyLab ms per call: 2.62 ms.
    
    SciPy function µs per call: 37942.59 µs.
    SciPy function ms per call: 37.94 ms.
    
    RustyLab is 14.46x quicker.
    
    ---- POISSON CDF ----
    
    RustyLab µs per call: 56556.45 µs.
    RustyLab ms per call: 56.56 ms.
    
    SciPy function µs per call: 66227.09 µs.
    SciPy function ms per call: 66.23 ms.
    
    RustyLab is 1.17x quicker.
    
    ---- POISSON SF ----
    
    RustyLab µs per call: 56606.90 µs.
    RustyLab ms per call: 56.61 ms.
    
    SciPy function µs per call: 65328.11 µs.
    SciPy function ms per call: 65.33 ms.
    
    RustyLab is 1.15x quicker.
    
    ---- POISSON PPF ----
    
    RustyLab µs per call: 164310.32 µs.
    RustyLab ms per call: 164.31 ms.
    
    SciPy function µs per call: 1372154.06 µs.
    SciPy function ms per call: 1372.15 ms.
    
    RustyLab is 8.35x quicker.
    
    ---- POISSON ISF ----
    
    RustyLab µs per call: 166447.03 µs.
    RustyLab ms per call: 166.45 ms.
    
    SciPy function µs per call: 1373188.12 µs.
    SciPy function ms per call: 1373.19 ms.
    
    RustyLab is 8.25x quicker.
    
    ---- RANDINT PMF ----
    
    RustyLab µs per call: 632.92 µs.
    RustyLab ms per call: 0.63 ms.
    
    SciPy function µs per call: 17460.81 µs.
    SciPy function ms per call: 17.46 ms.
    
    RustyLab is 27.59x quicker.
    
    ---- RANDINT CDF ----
    
    RustyLab µs per call: 1231.14 µs.
    RustyLab ms per call: 1.23 ms.
    
    SciPy function µs per call: 16028.21 µs.
    SciPy function ms per call: 16.03 ms.
    
    RustyLab is 13.02x quicker.
    
    ---- RANDINT SF ----
    
    RustyLab µs per call: 693.37 µs.
    RustyLab ms per call: 0.69 ms.
    
    SciPy function µs per call: 14256.44 µs.
    SciPy function ms per call: 14.26 ms.
    
    RustyLab is 20.56x quicker.
    
    ---- RANDINT PPF ----
    
    RustyLab µs per call: 2313.61 µs.
    RustyLab ms per call: 2.31 ms.
    
    SciPy function µs per call: 25248.55 µs.
    SciPy function ms per call: 25.25 ms.
    
    RustyLab is 10.91x quicker.
    
    ---- RANDINT ISF ----
    
    RustyLab µs per call: 2251.77 µs.
    RustyLab ms per call: 2.25 ms.
    
    SciPy function µs per call: 27398.15 µs.
    SciPy function ms per call: 27.40 ms.
    
    RustyLab is 12.17x quicker.
    
    ---- T PDF ----
    
    RustyLab µs per call: 150366.64 µs.
    RustyLab ms per call: 150.37 ms.
    
    SciPy function µs per call: 49078.68 µs.
    SciPy function ms per call: 49.08 ms.
    
    RustyLab is 0.33x slower.
    
    ---- T CDF ----
    
    RustyLab µs per call: 27322.83 µs.
    RustyLab ms per call: 27.32 ms.
    
    SciPy function µs per call: 186454.41 µs.
    SciPy function ms per call: 186.45 ms.
    
    RustyLab is 6.82x quicker.
    
    ---- T SF ----
    
    RustyLab µs per call: 27873.42 µs.
    RustyLab ms per call: 27.87 ms.
    
    SciPy function µs per call: 187882.13 µs.
    SciPy function ms per call: 187.88 ms.
    
    RustyLab is 6.74x quicker.
    
    ---- T PPF ----
    
    RustyLab µs per call: 328796.68 µs.
    RustyLab ms per call: 328.80 ms.
    
    SciPy function µs per call: 262658.01 µs.
    SciPy function ms per call: 262.66 ms.
    
    RustyLab is 0.80x slower.
    
    ---- T ISF ----
    
    RustyLab µs per call: 338593.01 µs.
    RustyLab ms per call: 338.59 ms.
    
    SciPy function µs per call: 264433.88 µs.
    SciPy function ms per call: 264.43 ms.
    
    RustyLab is 0.78x slower.
    
    ---- UNIFORM PDF ----
    
    RustyLab µs per call: 859.17 µs.
    RustyLab ms per call: 0.86 ms.
    
    SciPy function µs per call: 12246.76 µs.
    SciPy function ms per call: 12.25 ms.
    
    RustyLab is 14.25x quicker.
    
    ---- UNIFORM CDF ----
    
    RustyLab µs per call: 763.19 µs.
    RustyLab ms per call: 0.76 ms.
    
    SciPy function µs per call: 11963.49 µs.
    SciPy function ms per call: 11.96 ms.
    
    RustyLab is 15.68x quicker.
    
    ---- UNIFORM SF ----
    
    RustyLab µs per call: 841.22 µs.
    RustyLab ms per call: 0.84 ms.
    
    SciPy function µs per call: 12443.47 µs.
    SciPy function ms per call: 12.44 ms.
    
    RustyLab is 14.79x quicker.
    
    ---- UNIFORM PPF ----
    
    RustyLab µs per call: 1011.62 µs.
    RustyLab ms per call: 1.01 ms.
    
    SciPy function µs per call: 17168.74 µs.
    SciPy function ms per call: 17.17 ms.
    
    RustyLab is 16.97x quicker.
    
    ---- UNIFORM ISF ----
    
    RustyLab µs per call: 1185.40 µs.
    RustyLab ms per call: 1.19 ms.
    
    SciPy function µs per call: 15446.95 µs.
    SciPy function ms per call: 15.45 ms.
    
    RustyLab is 13.03x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- ALL DISTRIBUTIONS - EXPRESSION - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
# `rustylab.expr.stats` against what a Polars user writes to call SciPy from a query:
# `map_batches`, which hands the column over as one NumPy array.
RUNS = 10
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for dist, (rl_params, sc_params, column) in DISTRIBUTIONS.items():
    expr_dist, sc_dist = getattr(expr.stats, dist), getattr(sc, dist)
    frame = data.with_columns(column.alias("x"))
    density = "pmf" if dist in DISCRETE else "pdf"

    for method, argument in ((density, "x"), ("cdf", "x"), ("sf", "x"), ("ppf", "q"), ("isf", "q")):
        expr_func, sc_func = getattr(expr_dist, method), getattr(sc_dist, method)
        rustylab_query = lambda: frame.select(expr_func(argument, *rl_params).cast(pl.Float64).alias("out"))
        scipy_query = lambda: frame.select(
            pl.col(argument).map_batches(lambda s: pl.Series(sc_func(s.to_numpy(), *sc_params)), return_dtype = pl.Float64).alias("out")
        )

        # Doubles as a correctness check, and warms both queries before the first run.
        assert np.allclose(rustylab_query()["out"].to_numpy(), scipy_query()["out"].to_numpy(), rtol = 1e-8, atol = 1e-300, equal_nan = True), (dist, method)

        rustylab_time_per_call = timeit(rustylab_query, number = RUNS) / RUNS
        alt_func_time_per_call = timeit(scipy_query, number = RUNS) / RUNS

        print(f"---- {dist.upper()} {method.upper()} ----")

        print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
        print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

        print(f"\nSciPy (map_batches) µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
        print(f"SciPy (map_batches) ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

        ratio = alt_func_time_per_call / rustylab_time_per_call
        benchmark_results.append(ratio)
        print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 10. Rows per call: 1,000,000.
    ---- BERNOULLI PMF ----
    
    RustyLab µs per call: 1089.82 µs.
    RustyLab ms per call: 1.09 ms.
    
    SciPy (map_batches) µs per call: 10784.48 µs.
    SciPy (map_batches) ms per call: 10.78 ms.
    
    RustyLab is 9.90x quicker.
    
    ---- BERNOULLI CDF ----
    
    RustyLab µs per call: 1029.40 µs.
    RustyLab ms per call: 1.03 ms.
    
    SciPy (map_batches) µs per call: 9013.01 µs.
    SciPy (map_batches) ms per call: 9.01 ms.
    
    RustyLab is 8.76x quicker.
    
    ---- BERNOULLI SF ----
    
    RustyLab µs per call: 960.20 µs.
    RustyLab ms per call: 0.96 ms.
    
    SciPy (map_batches) µs per call: 6973.11 µs.
    SciPy (map_batches) ms per call: 6.97 ms.
    
    RustyLab is 7.26x quicker.
    
    ---- BERNOULLI PPF ----
    
    RustyLab µs per call: 2117.35 µs.
    RustyLab ms per call: 2.12 ms.
    
    SciPy (map_batches) µs per call: 62337.34 µs.
    SciPy (map_batches) ms per call: 62.34 ms.
    
    RustyLab is 29.44x quicker.
    
    ---- BERNOULLI ISF ----
    
    RustyLab µs per call: 1595.81 µs.
    RustyLab ms per call: 1.60 ms.
    
    SciPy (map_batches) µs per call: 60780.02 µs.
    SciPy (map_batches) ms per call: 60.78 ms.
    
    RustyLab is 38.09x quicker.
    
    ---- BETA PDF ----
    
    RustyLab µs per call: 145274.95 µs.
    RustyLab ms per call: 145.27 ms.
    
    SciPy (map_batches) µs per call: 66159.91 µs.
    SciPy (map_batches) ms per call: 66.16 ms.
    
    RustyLab is 0.46x slower.
    
    ---- BETA CDF ----
    
    RustyLab µs per call: 39893.99 µs.
    RustyLab ms per call: 39.89 ms.
    
    SciPy (map_batches) µs per call: 36666.15 µs.
    SciPy (map_batches) ms per call: 36.67 ms.
    
    RustyLab is 0.92x slower.
    
    ---- BETA SF ----
    
    RustyLab µs per call: 38671.33 µs.
    RustyLab ms per call: 38.67 ms.
    
    SciPy (map_batches) µs per call: 544095.22 µs.
    SciPy (map_batches) ms per call: 544.10 ms.
    
    RustyLab is 14.07x quicker.
    
    ---- BETA PPF ----
    
    RustyLab µs per call: 60194.51 µs.
    RustyLab ms per call: 60.19 ms.
    
    SciPy (map_batches) µs per call: 525955.38 µs.
    SciPy (map_batches) ms per call: 525.96 ms.
    
    RustyLab is 8.74x quicker.
    
    ---- BETA ISF ----
    
    RustyLab µs per call: 65038.10 µs.
    RustyLab ms per call: 65.04 ms.
    
    SciPy (map_batches) µs per call: 530618.47 µs.
    SciPy (map_batches) ms per call: 530.62 ms.
    
    RustyLab is 8.16x quicker.
    
    ---- BINOM PMF ----
    
    RustyLab µs per call: 8054.50 µs.
    RustyLab ms per call: 8.05 ms.
    
    SciPy (map_batches) µs per call: 74953.07 µs.
    SciPy (map_batches) ms per call: 74.95 ms.
    
    RustyLab is 9.31x quicker.
    
    ---- BINOM CDF ----
    
    RustyLab µs per call: 69236.95 µs.
    RustyLab ms per call: 69.24 ms.
    
    SciPy (map_batches) µs per call: 50206.40 µs.
    SciPy (map_batches) ms per call: 50.21 ms.
    
    RustyLab is 0.73x slower.
    
    ---- BINOM SF ----
    
    RustyLab µs per call: 79375.09 µs.
    RustyLab ms per call: 79.38 ms.
    
    SciPy (map_batches) µs per call: 49984.54 µs.
    SciPy (map_batches) ms per call: 49.98 ms.
    
    RustyLab is 0.63x slower.
    
    ---- BINOM PPF ----
    
    RustyLab µs per call: 241083.60 µs.
    RustyLab ms per call: 241.08 ms.
    
    SciPy (map_batches) µs per call: 277900.67 µs.
    SciPy (map_batches) ms per call: 277.90 ms.
    
    RustyLab is 1.15x quicker.
    
    ---- BINOM ISF ----
    
    RustyLab µs per call: 382732.46 µs.
    RustyLab ms per call: 382.73 ms.
    
    SciPy (map_batches) µs per call: 280089.39 µs.
    SciPy (map_batches) ms per call: 280.09 ms.
    
    RustyLab is 0.73x slower.
    
    ---- CAUCHY PDF ----
    
    RustyLab µs per call: 1168.31 µs.
    RustyLab ms per call: 1.17 ms.
    
    SciPy (map_batches) µs per call: 10472.79 µs.
    SciPy (map_batches) ms per call: 10.47 ms.
    
    RustyLab is 8.96x quicker.
    
    ---- CAUCHY CDF ----
    
    RustyLab µs per call: 2307.11 µs.
    RustyLab ms per call: 2.31 ms.
    
    SciPy (map_batches) µs per call: 13594.70 µs.
    SciPy (map_batches) ms per call: 13.59 ms.
    
    RustyLab is 5.89x quicker.
    
    ---- CAUCHY SF ----
    
    RustyLab µs per call: 2366.59 µs.
    RustyLab ms per call: 2.37 ms.
    
    SciPy (map_batches) µs per call: 11617.26 µs.
    SciPy (map_batches) ms per call: 11.62 ms.
    
    RustyLab is 4.91x quicker.
    
    ---- CAUCHY PPF ----
    
    RustyLab µs per call: 2391.34 µs.
    RustyLab ms per call: 2.39 ms.
    
    SciPy (map_batches) µs per call: 29151.16 µs.
    SciPy (map_batches) ms per call: 29.15 ms.
    
    RustyLab is 12.19x quicker.
    
    ---- CAUCHY ISF ----
    
    RustyLab µs per call: 2736.63 µs.
    RustyLab ms per call: 2.74 ms.
    
    SciPy (map_batches) µs per call: 29124.87 µs.
    SciPy (map_batches) ms per call: 29.12 ms.
    
    RustyLab is 10.64x quicker.
    
    ---- CHI2 PDF ----
    
    RustyLab µs per call: 27140.76 µs.
    RustyLab ms per call: 27.14 ms.
    
    SciPy (map_batches) µs per call: 22187.90 µs.
    SciPy (map_batches) ms per call: 22.19 ms.
    
    RustyLab is 0.82x slower.
    
    ---- CHI2 CDF ----
    
    RustyLab µs per call: 21152.31 µs.
    RustyLab ms per call: 21.15 ms.
    
    SciPy (map_batches) µs per call: 50922.95 µs.
    SciPy (map_batches) ms per call: 50.92 ms.
    
    RustyLab is 2.41x quicker.
    
    ---- CHI2 SF ----
    
    RustyLab µs per call: 20908.94 µs.
    RustyLab ms per call: 20.91 ms.
    
    SciPy (map_batches) µs per call: 50164.66 µs.
    SciPy (map_batches) ms per call: 50.16 ms.
    
    RustyLab is 2.40x quicker.
    
    ---- CHI2 PPF ----
    
    RustyLab µs per call: 78649.28 µs.
    RustyLab ms per call: 78.65 ms.
    
    SciPy (map_batches) µs per call: 268747.30 µs.
    SciPy (map_batches) ms per call: 268.75 ms.
    
    RustyLab is 3.42x quicker.
    
    ---- CHI2 ISF ----
    
    RustyLab µs per call: 77024.67 µs.
    RustyLab ms per call: 77.02 ms.
    
    SciPy (map_batches) µs per call: 264967.40 µs.
    SciPy (map_batches) ms per call: 264.97 ms.
    
    RustyLab is 3.44x quicker.
    
    ---- EXPON PDF ----
    
    RustyLab µs per call: 1451.42 µs.
    RustyLab ms per call: 1.45 ms.
    
    SciPy (map_batches) µs per call: 10341.75 µs.
    SciPy (map_batches) ms per call: 10.34 ms.
    
    RustyLab is 7.13x quicker.
    
    ---- EXPON CDF ----
    
    RustyLab µs per call: 1777.32 µs.
    RustyLab ms per call: 1.78 ms.
    
    SciPy (map_batches) µs per call: 15269.61 µs.
    SciPy (map_batches) ms per call: 15.27 ms.
    
    RustyLab is 8.59x quicker.
    
    ---- EXPON SF ----
    
    RustyLab µs per call: 1313.47 µs.
    RustyLab ms per call: 1.31 ms.
    
    SciPy (map_batches) µs per call: 11138.11 µs.
    SciPy (map_batches) ms per call: 11.14 ms.
    
    RustyLab is 8.48x quicker.
    
    ---- EXPON PPF ----
    
    RustyLab µs per call: 22425.52 µs.
    RustyLab ms per call: 22.43 ms.
    
    SciPy (map_batches) µs per call: 19891.81 µs.
    SciPy (map_batches) ms per call: 19.89 ms.
    
    RustyLab is 0.89x slower.
    
    ---- EXPON ISF ----
    
    RustyLab µs per call: 22180.58 µs.
    RustyLab ms per call: 22.18 ms.
    
    SciPy (map_batches) µs per call: 12825.50 µs.
    SciPy (map_batches) ms per call: 12.83 ms.
    
    RustyLab is 0.58x slower.
    
    ---- F PDF ----
    
    RustyLab µs per call: 156666.54 µs.
    RustyLab ms per call: 156.67 ms.
    
    SciPy (map_batches) µs per call: 59909.70 µs.
    SciPy (map_batches) ms per call: 59.91 ms.
    
    RustyLab is 0.38x slower.
    
    ---- F CDF ----
    
    RustyLab µs per call: 34393.55 µs.
    RustyLab ms per call: 34.39 ms.
    
    SciPy (map_batches) µs per call: 262732.16 µs.
    SciPy (map_batches) ms per call: 262.73 ms.
    
    RustyLab is 7.64x quicker.
    
    ---- F SF ----
    
    RustyLab µs per call: 34147.36 µs.
    RustyLab ms per call: 34.15 ms.
    
    SciPy (map_batches) µs per call: 265958.84 µs.
    SciPy (map_batches) ms per call: 265.96 ms.
    
    RustyLab is 7.79x quicker.
    
    ---- F PPF ----
    
    RustyLab µs per call: 163351.08 µs.
    RustyLab ms per call: 163.35 ms.
    
    SciPy (map_batches) µs per call: 924609.60 µs.
    SciPy (map_batches) ms per call: 924.61 ms.
    
    RustyLab is 5.66x quicker.
    
    ---- F ISF ----
    
    RustyLab µs per call: 157775.77 µs.
    RustyLab ms per call: 157.78 ms.
    
    SciPy (map_batches) µs per call: 925767.19 µs.
    SciPy (map_batches) ms per call: 925.77 ms.
    
    RustyLab is 5.87x quicker.
    
    ---- GAMMA PDF ----
    
    RustyLab µs per call: 30491.56 µs.
    RustyLab ms per call: 30.49 ms.
    
    SciPy (map_batches) µs per call: 21402.06 µs.
    SciPy (map_batches) ms per call: 21.40 ms.
    
    RustyLab is 0.70x slower.
    
    ---- GAMMA CDF ----
    
    RustyLab µs per call: 27393.87 µs.
    RustyLab ms per call: 27.39 ms.
    
    SciPy (map_batches) µs per call: 87842.19 µs.
    SciPy (map_batches) ms per call: 87.84 ms.
    
    RustyLab is 3.21x quicker.
    
    ---- GAMMA SF ----
    
    RustyLab µs per call: 26089.78 µs.
    RustyLab ms per call: 26.09 ms.
    
    SciPy (map_batches) µs per call: 85568.18 µs.
    SciPy (map_batches) ms per call: 85.57 ms.
    
    RustyLab is 3.28x quicker.
    
    ---- GAMMA PPF ----
    
    RustyLab µs per call: 98586.73 µs.
    RustyLab ms per call: 98.59 ms.
    
    SciPy (map_batches) µs per call: 351598.18 µs.
    SciPy (map_batches) ms per call: 351.60 ms.
    
    RustyLab is 3.57x quicker.
    
    ---- GAMMA ISF ----
    
    RustyLab µs per call: 99249.25 µs.
    RustyLab ms per call: 99.25 ms.
    
    SciPy (map_batches) µs per call: 347780.37 µs.
    SciPy (map_batches) ms per call: 347.78 ms.
    
    RustyLab is 3.50x quicker.
    
    ---- NORM PDF ----
    
    RustyLab µs per call: 1688.70 µs.
    RustyLab ms per call: 1.69 ms.
    
    SciPy (map_batches) µs per call: 11182.34 µs.
    SciPy (map_batches) ms per call: 11.18 ms.
    
    RustyLab is 6.62x quicker.
    
    ---- NORM CDF ----
    
    RustyLab µs per call: 10548.32 µs.
    RustyLab ms per call: 10.55 ms.
    
    SciPy (map_batches) µs per call: 21961.98 µs.
    SciPy (map_batches) ms per call: 21.96 ms.
    
    RustyLab is 2.08x quicker.
    
    ---- NORM SF ----
    
    RustyLab µs per call: 10439.85 µs.
    RustyLab ms per call: 10.44 ms.
    
    SciPy (map_batches) µs per call: 23979.34 µs.
    SciPy (map_batches) ms per call: 23.98 ms.
    
    RustyLab is 2.30x quicker.
    
    ---- NORM PPF ----
    
    RustyLab µs per call: 9502.23 µs.
    RustyLab ms per call: 9.50 ms.
    
    SciPy (map_batches) µs per call: 23122.51 µs.
    SciPy (map_batches) ms per call: 23.12 ms.
    
    RustyLab is 2.43x quicker.
    
    ---- NORM ISF ----
    
    RustyLab µs per call: 9694.71 µs.
    RustyLab ms per call: 9.69 ms.
    
    SciPy (map_batches) µs per call: 22602.11 µs.
    SciPy (map_batches) ms per call: 22.60 ms.
    
    RustyLab is 2.33x quicker.
    
    ---- POISSON PMF ----
    
    RustyLab µs per call: 2698.11 µs.
    RustyLab ms per call: 2.70 ms.
    
    SciPy (map_batches) µs per call: 31601.54 µs.
    SciPy (map_batches) ms per call: 31.60 ms.
    
    RustyLab is 11.71x quicker.
    
    ---- POISSON CDF ----
    
    RustyLab µs per call: 57963.62 µs.
    RustyLab ms per call: 57.96 ms.
    
    SciPy (map_batches) µs per call: 60999.96 µs.
    SciPy (map_batches) ms per call: 61.00 ms.
    
    RustyLab is 1.05x quicker.
    
    ---- POISSON SF ----
    
    RustyLab µs per call: 58445.03 µs.
    RustyLab ms per call: 58.45 ms.
    
    SciPy (map_batches) µs per call: 60677.84 µs.
    SciPy (map_batches) ms per call: 60.68 ms.
    
    RustyLab is 1.04x quicker.
    
    ---- POISSON PPF ----
    
    RustyLab µs per call: 164918.92 µs.
    RustyLab ms per call: 164.92 ms.
    
    SciPy (map_batches) µs per call: 1368597.32 µs.
    SciPy (map_batches) ms per call: 1368.60 ms.
    
    RustyLab is 8.30x quicker.
    
    ---- POISSON ISF ----
    
    RustyLab µs per call: 174613.73 µs.
    RustyLab ms per call: 174.61 ms.
    
    SciPy (map_batches) µs per call: 1371078.29 µs.
    SciPy (map_batches) ms per call: 1371.08 ms.
    
    RustyLab is 7.85x quicker.
    
    ---- RANDINT PMF ----
    
    RustyLab µs per call: 860.15 µs.
    RustyLab ms per call: 0.86 ms.
    
    SciPy (map_batches) µs per call: 14462.35 µs.
    SciPy (map_batches) ms per call: 14.46 ms.
    
    RustyLab is 16.81x quicker.
    
    ---- RANDINT CDF ----
    
    RustyLab µs per call: 917.75 µs.
    RustyLab ms per call: 0.92 ms.
    
    SciPy (map_batches) µs per call: 11445.76 µs.
    SciPy (map_batches) ms per call: 11.45 ms.
    
    RustyLab is 12.47x quicker.
    
    ---- RANDINT SF ----
    
    RustyLab µs per call: 869.87 µs.
    RustyLab ms per call: 0.87 ms.
    
    SciPy (map_batches) µs per call: 10627.72 µs.
    SciPy (map_batches) ms per call: 10.63 ms.
    
    RustyLab is 12.22x quicker.
    
    ---- RANDINT PPF ----
    
    RustyLab µs per call: 3477.29 µs.
    RustyLab ms per call: 3.48 ms.
    
    SciPy (map_batches) µs per call: 22510.41 µs.
    SciPy (map_batches) ms per call: 22.51 ms.
    
    RustyLab is 6.47x quicker.
    
    ---- RANDINT ISF ----
    
    RustyLab µs per call: 3014.88 µs.
    RustyLab ms per call: 3.01 ms.
    
    SciPy (map_batches) µs per call: 24205.20 µs.
    SciPy (map_batches) ms per call: 24.21 ms.
    
    RustyLab is 8.03x quicker.
    
    ---- T PDF ----
    
    RustyLab µs per call: 149891.10 µs.
    RustyLab ms per call: 149.89 ms.
    
    SciPy (map_batches) µs per call: 46077.93 µs.
    SciPy (map_batches) ms per call: 46.08 ms.
    
    RustyLab is 0.31x slower.
    
    ---- T CDF ----
    
    RustyLab µs per call: 28878.56 µs.
    RustyLab ms per call: 28.88 ms.
    
    SciPy (map_batches) µs per call: 182481.37 µs.
    SciPy (map_batches) ms per call: 182.48 ms.
    
    RustyLab is 6.32x quicker.
    
    ---- T SF ----
    
    RustyLab µs per call: 28008.96 µs.
    RustyLab ms per call: 28.01 ms.
    
    SciPy (map_batches) µs per call: 184812.86 µs.
    SciPy (map_batches) ms per call: 184.81 ms.
    
    RustyLab is 6.60x quicker.
    
    ---- T PPF ----
    
    RustyLab µs per call: 349273.78 µs.
    RustyLab ms per call: 349.27 ms.
    
    SciPy (map_batches) µs per call: 259505.67 µs.
    SciPy (map_batches) ms per call: 259.51 ms.
    
    RustyLab is 0.74x slower.
    
    ---- T ISF ----
    
    RustyLab µs per call: 343097.41 µs.
    RustyLab ms per call: 343.10 ms.
    
    SciPy (map_batches) µs per call: 259720.63 µs.
    SciPy (map_batches) ms per call: 259.72 ms.
    
    RustyLab is 0.76x slower.
    
    ---- UNIFORM PDF ----
    
    RustyLab µs per call: 1016.93 µs.
    RustyLab ms per call: 1.02 ms.
    
    SciPy (map_batches) µs per call: 8073.08 µs.
    SciPy (map_batches) ms per call: 8.07 ms.
    
    RustyLab is 7.94x quicker.
    
    ---- UNIFORM CDF ----
    
    RustyLab µs per call: 932.60 µs.
    RustyLab ms per call: 0.93 ms.
    
    SciPy (map_batches) µs per call: 8190.73 µs.
    SciPy (map_batches) ms per call: 8.19 ms.
    
    RustyLab is 8.78x quicker.
    
    ---- UNIFORM SF ----
    
    RustyLab µs per call: 1381.64 µs.
    RustyLab ms per call: 1.38 ms.
    
    SciPy (map_batches) µs per call: 8450.54 µs.
    SciPy (map_batches) ms per call: 8.45 ms.
    
    RustyLab is 6.12x quicker.
    
    ---- UNIFORM PPF ----
    
    RustyLab µs per call: 1238.02 µs.
    RustyLab ms per call: 1.24 ms.
    
    SciPy (map_batches) µs per call: 12128.16 µs.
    SciPy (map_batches) ms per call: 12.13 ms.
    
    RustyLab is 9.80x quicker.
    
    ---- UNIFORM ISF ----
    
    RustyLab µs per call: 1448.92 µs.
    RustyLab ms per call: 1.45 ms.
    
    SciPy (map_batches) µs per call: 12119.59 µs.
    SciPy (map_batches) ms per call: 12.12 ms.
    
    RustyLab is 8.36x quicker.
    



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

    On average, RustyLab is 22.05x quicker than alternative module(s).
    RustyLab was slower in 24 out of 273 individual tests (8.8%).

