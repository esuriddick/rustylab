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
import rustylab.special as rl
import scipy
import scipy.special as sc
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
    Benchmark execution: 21 December 2026 (14:57:24) (Timezone: GMT)



```python
#-----------------------------------------------------------------------------#
# ---- RESULTS - STORE
#-----------------------------------------------------------------------------#
benchmark_results = []
```


```python
#-----------------------------------------------------------------------------#
# ---- ALL FUNCTIONS - SCALAR
#-----------------------------------------------------------------------------#
# RustyLab function: (SciPy function, arguments)
SCALAR_FUNCTIONS = {
    "gamma":        (sc.gamma,        (10,)),
    "lgamma":       (sc.gammaln,      (10,)),
    "digamma":      (sc.digamma,      (5,)),
    "gammainc":     (sc.gammainc,     (1.5, 2.5)),
    "gammaincc":    (sc.gammaincc,    (1.5, 2.5)),
    "gammaincinv":  (sc.gammaincinv,  (1.5, 0.765)),
    "gammainccinv": (sc.gammainccinv, (1.5, 0.765)),
    "beta":         (sc.beta,         (1, 20)),
    "lbeta":        (sc.betaln,       (1, 20)),
    "betainc":      (sc.betainc,      (1.5, 5, 0.765)),
    "betaincc":     (sc.betaincc,     (1.5, 5, 0.765)),
    "betaincinv":   (sc.betaincinv,   (1.5, 5, 0.765)),
    "betainccinv":  (sc.betainccinv,  (1.5, 5, 0.765)),
    "factorial":    (sc.factorial,    (10,)),
    "lfactorial":   (lambda k: sc.gammaln(k + 1), (10,)),
    "erf":          (sc.erf,          (1,)),
    "erfc":         (sc.erfc,         (1,)),
    "logit":        (sc.logit,        (0.25,)),
    "expit":        (sc.expit,        (-2.0,)),
    "log_expit":    (sc.log_expit,    (-2.0,)),
}

RUNS = 100
print(f"Number of runs: {RUNS}.")

for name, (sc_func, arguments) in SCALAR_FUNCTIONS.items():
    rl_func = getattr(rl, name)

    # Doubles as a correctness check, and warms both functions before the first run.
    assert np.allclose(rl_func(*arguments), sc_func(*arguments), rtol = 1e-9, equal_nan = True), name

    rustylab_time_per_call = timeit(lambda: rl_func(*arguments), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc_func(*arguments), number = RUNS) / RUNS

    print(f"---- {name.upper()} ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 100.
    ---- GAMMA ----
    
    RustyLab µs per call: 0.08 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.57 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 7.54x quicker.
    
    ---- LGAMMA ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.57 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 8.32x quicker.
    
    ---- DIGAMMA ----
    
    RustyLab µs per call: 0.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.56 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 8.81x quicker.
    
    ---- GAMMAINC ----
    
    RustyLab µs per call: 0.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.67 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.35x quicker.
    
    ---- GAMMAINCC ----
    
    RustyLab µs per call: 0.28 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.59 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.09x quicker.
    
    ---- GAMMAINCINV ----
    
    RustyLab µs per call: 0.90 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.90 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.00x slower.
    
    ---- GAMMAINCCINV ----
    
    RustyLab µs per call: 0.85 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.74 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 0.88x slower.
    
    ---- BETA ----
    
    RustyLab µs per call: 0.09 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.29 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 15.03x quicker.
    
    ---- LBETA ----
    
    RustyLab µs per call: 0.29 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.75 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 2.53x quicker.
    
    ---- BETAINC ----
    
    RustyLab µs per call: 0.22 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.04 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 4.66x quicker.
    
    ---- BETAINCC ----
    
    RustyLab µs per call: 0.31 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.92 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 6.13x quicker.
    
    ---- BETAINCINV ----
    
    RustyLab µs per call: 1.77 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.85 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.05x quicker.
    
    ---- BETAINCCINV ----
    
    RustyLab µs per call: 0.67 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.31 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.96x quicker.
    
    ---- FACTORIAL ----
    
    RustyLab µs per call: 0.07 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 4.17 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 63.62x quicker.
    
    ---- LFACTORIAL ----
    
    RustyLab µs per call: 0.06 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.68 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 10.52x quicker.
    
    ---- ERF ----
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.60 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 3.21x quicker.
    
    ---- ERFC ----
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 1.02 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 5.43x quicker.
    
    ---- LOGIT ----
    
    RustyLab µs per call: 0.21 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.32 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.54x quicker.
    
    ---- EXPIT ----
    
    RustyLab µs per call: 0.18 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.31 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 1.67x quicker.
    
    ---- LOG_EXPIT ----
    
    RustyLab µs per call: 0.19 µs.
    RustyLab ms per call: 0.00 ms.
    
    SciPy function µs per call: 0.14 µs.
    SciPy function ms per call: 0.00 ms.
    
    RustyLab is 0.77x slower.
    



```python
#-----------------------------------------------------------------------------#
# ---- ALL FUNCTIONS - PL.SERIES - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
n = 1_000_000
rng = np.random.default_rng(0)
data = pl.DataFrame({
    "x": rng.uniform(0.1, 20.0, n),     # gamma family
    "a": rng.uniform(0.5, 10.0, n),     # shape parameters
    "b": rng.uniform(0.5, 10.0, n),
    "p": rng.uniform(0.001, 0.999, n),  # probabilities, for the inverses and logit
    "z": rng.normal(0.0, 3.0, n),       # erf family and expit
    "k": rng.integers(0, 170, n),       # factorial, below where it overflows
})

# RustyLab function: (SciPy function, argument columns)
FUNCTIONS = {
    "gamma":        (sc.gamma,        ("x",)),
    "lgamma":       (sc.gammaln,      ("x",)),
    "digamma":      (sc.digamma,      ("x",)),
    "gammainc":     (sc.gammainc,     ("a", "x")),
    "gammaincc":    (sc.gammaincc,    ("a", "x")),
    "gammaincinv":  (sc.gammaincinv,  ("a", "p")),
    "gammainccinv": (sc.gammainccinv, ("a", "p")),
    "beta":         (sc.beta,         ("a", "b")),
    "lbeta":        (sc.betaln,       ("a", "b")),
    "betainc":      (sc.betainc,      ("a", "b", "p")),
    "betaincc":     (sc.betaincc,     ("a", "b", "p")),
    "betaincinv":   (sc.betaincinv,   ("a", "b", "p")),
    "betainccinv":  (sc.betainccinv,  ("a", "b", "p")),
    "factorial":    (sc.factorial,    ("k",)),
    "lfactorial":   (lambda k: sc.gammaln(k + 1), ("k",)),
    "erf":          (sc.erf,          ("z",)),
    "erfc":         (sc.erfc,         ("z",)),
    "logit":        (sc.logit,        ("p",)),
    "expit":        (sc.expit,        ("z",)),
    "log_expit":    (sc.log_expit,    ("z",)),
}

RUNS = 5
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for name, (sc_func, columns) in FUNCTIONS.items():
    rl_func = getattr(rl, name)

    # Hoisted out of the timing: converting the columns would otherwise dominate it.
    series = [data[c] for c in columns]
    arrays = [s.to_numpy() for s in series]

    # Doubles as a correctness check, and warms both functions before the first run.
    assert np.allclose(rl_func(*series).to_numpy(), sc_func(*arrays), rtol = 1e-9, equal_nan = True), name

    rustylab_time_per_call = timeit(lambda: rl_func(*series), number = RUNS) / RUNS
    alt_func_time_per_call = timeit(lambda: sc_func(*arrays), number = RUNS) / RUNS

    print(f"---- {name.upper()} ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy function µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy function ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 5. Rows per call: 1,000,000.
    ---- GAMMA ----
    
    RustyLab µs per call: 41317.11 µs.
    RustyLab ms per call: 41.32 ms.
    
    SciPy function µs per call: 18560.80 µs.
    SciPy function ms per call: 18.56 ms.
    
    RustyLab is 0.45x slower.
    
    ---- LGAMMA ----
    
    RustyLab µs per call: 5960.96 µs.
    RustyLab ms per call: 5.96 ms.
    
    SciPy function µs per call: 18412.54 µs.
    SciPy function ms per call: 18.41 ms.
    
    RustyLab is 3.09x quicker.
    
    ---- DIGAMMA ----
    
    RustyLab µs per call: 2002.18 µs.
    RustyLab ms per call: 2.00 ms.
    
    SciPy function µs per call: 14800.68 µs.
    SciPy function ms per call: 14.80 ms.
    
    RustyLab is 7.39x quicker.
    
    ---- GAMMAINC ----
    
    RustyLab µs per call: 63960.48 µs.
    RustyLab ms per call: 63.96 ms.
    
    SciPy function µs per call: 81266.83 µs.
    SciPy function ms per call: 81.27 ms.
    
    RustyLab is 1.27x quicker.
    
    ---- GAMMAINCC ----
    
    RustyLab µs per call: 61902.88 µs.
    RustyLab ms per call: 61.90 ms.
    
    SciPy function µs per call: 81934.38 µs.
    SciPy function ms per call: 81.93 ms.
    
    RustyLab is 1.32x quicker.
    
    ---- GAMMAINCINV ----
    
    RustyLab µs per call: 126716.09 µs.
    RustyLab ms per call: 126.72 ms.
    
    SciPy function µs per call: 354181.85 µs.
    SciPy function ms per call: 354.18 ms.
    
    RustyLab is 2.80x quicker.
    
    ---- GAMMAINCCINV ----
    
    RustyLab µs per call: 125372.99 µs.
    RustyLab ms per call: 125.37 ms.
    
    SciPy function µs per call: 404290.69 µs.
    SciPy function ms per call: 404.29 ms.
    
    RustyLab is 3.22x quicker.
    
    ---- BETA ----
    
    RustyLab µs per call: 121524.95 µs.
    RustyLab ms per call: 121.52 ms.
    
    SciPy function µs per call: 47502.72 µs.
    SciPy function ms per call: 47.50 ms.
    
    RustyLab is 0.39x slower.
    
    ---- LBETA ----
    
    RustyLab µs per call: 15629.90 µs.
    RustyLab ms per call: 15.63 ms.
    
    SciPy function µs per call: 49345.30 µs.
    SciPy function ms per call: 49.35 ms.
    
    RustyLab is 3.16x quicker.
    
    ---- BETAINC ----
    
    RustyLab µs per call: 65254.75 µs.
    RustyLab ms per call: 65.25 ms.
    
    SciPy function µs per call: 268970.49 µs.
    SciPy function ms per call: 268.97 ms.
    
    RustyLab is 4.12x quicker.
    
    ---- BETAINCC ----
    
    RustyLab µs per call: 63546.29 µs.
    RustyLab ms per call: 63.55 ms.
    
    SciPy function µs per call: 3292466.01 µs.
    SciPy function ms per call: 3292.47 ms.
    
    RustyLab is 51.81x quicker.
    
    ---- BETAINCINV ----
    
    RustyLab µs per call: 173886.65 µs.
    RustyLab ms per call: 173.89 ms.
    
    SciPy function µs per call: 1135056.90 µs.
    SciPy function ms per call: 1135.06 ms.
    
    RustyLab is 6.53x quicker.
    
    ---- BETAINCCINV ----
    
    RustyLab µs per call: 182708.88 µs.
    RustyLab ms per call: 182.71 ms.
    
    SciPy function µs per call: 1134585.95 µs.
    SciPy function ms per call: 1134.59 ms.
    
    RustyLab is 6.21x quicker.
    
    ---- FACTORIAL ----
    
    RustyLab µs per call: 1339.06 µs.
    RustyLab ms per call: 1.34 ms.
    
    SciPy function µs per call: 30872.25 µs.
    SciPy function ms per call: 30.87 ms.
    
    RustyLab is 23.06x quicker.
    
    ---- LFACTORIAL ----
    
    RustyLab µs per call: 1452.36 µs.
    RustyLab ms per call: 1.45 ms.
    
    SciPy function µs per call: 10796.89 µs.
    SciPy function ms per call: 10.80 ms.
    
    RustyLab is 7.43x quicker.
    
    ---- ERF ----
    
    RustyLab µs per call: 9076.54 µs.
    RustyLab ms per call: 9.08 ms.
    
    SciPy function µs per call: 12840.13 µs.
    SciPy function ms per call: 12.84 ms.
    
    RustyLab is 1.41x quicker.
    
    ---- ERFC ----
    
    RustyLab µs per call: 9462.25 µs.
    RustyLab ms per call: 9.46 ms.
    
    SciPy function µs per call: 12553.95 µs.
    SciPy function ms per call: 12.55 ms.
    
    RustyLab is 1.33x quicker.
    
    ---- LOGIT ----
    
    RustyLab µs per call: 1527.85 µs.
    RustyLab ms per call: 1.53 ms.
    
    SciPy function µs per call: 10329.02 µs.
    SciPy function ms per call: 10.33 ms.
    
    RustyLab is 6.76x quicker.
    
    ---- EXPIT ----
    
    RustyLab µs per call: 1189.79 µs.
    RustyLab ms per call: 1.19 ms.
    
    SciPy function µs per call: 4472.87 µs.
    SciPy function ms per call: 4.47 ms.
    
    RustyLab is 3.76x quicker.
    
    ---- LOG_EXPIT ----
    
    RustyLab µs per call: 1789.10 µs.
    RustyLab ms per call: 1.79 ms.
    
    SciPy function µs per call: 13373.22 µs.
    SciPy function ms per call: 13.37 ms.
    
    RustyLab is 7.47x quicker.
    



```python
#-----------------------------------------------------------------------------#
# ---- ALL FUNCTIONS - EXPRESSION - 1 MILLION ROWS
#-----------------------------------------------------------------------------#
# `rustylab.expr.special` against what a Polars user writes to call SciPy from a query:
# `map_batches`, which hands the columns over as NumPy arrays.
RUNS = 5
print(f"Number of runs: {RUNS}. Rows per call: {n:,}.")

for name, (sc_func, columns) in FUNCTIONS.items():
    expr_func = getattr(expr.special, name)
    rustylab_query = lambda: data.select(expr_func(*columns).alias("out"))
    scipy_query = lambda: data.select(
        pl.map_batches(list(columns), lambda s: pl.Series(sc_func(*[c.to_numpy() for c in s])), return_dtype = pl.Float64).alias("out")
    )

    # Doubles as a correctness check, and warms both queries before the first run.
    assert np.allclose(rustylab_query()["out"].to_numpy(), scipy_query()["out"].to_numpy(), rtol = 1e-9, equal_nan = True), name

    rustylab_time_per_call = timeit(rustylab_query, number = RUNS) / RUNS
    alt_func_time_per_call = timeit(scipy_query, number = RUNS) / RUNS

    print(f"---- {name.upper()} ----")

    print(f"\nRustyLab µs per call: {rustylab_time_per_call * 1_000_000:.2f} µs.")
    print(f"RustyLab ms per call: {rustylab_time_per_call * 1_000:.2f} ms.")

    print(f"\nSciPy (map_batches) µs per call: {alt_func_time_per_call * 1_000_000:.2f} µs.")
    print(f"SciPy (map_batches) ms per call: {alt_func_time_per_call * 1_000:.2f} ms.")

    ratio = alt_func_time_per_call / rustylab_time_per_call
    benchmark_results.append(ratio)
    print(f"\nRustyLab is {ratio:.2f}x {'slower' if ratio < 1 else 'quicker'}.\n")
```

    Number of runs: 5. Rows per call: 1,000,000.
    ---- GAMMA ----
    
    RustyLab µs per call: 41956.83 µs.
    RustyLab ms per call: 41.96 ms.
    
    SciPy (map_batches) µs per call: 18742.34 µs.
    SciPy (map_batches) ms per call: 18.74 ms.
    
    RustyLab is 0.45x slower.
    
    ---- LGAMMA ----
    
    RustyLab µs per call: 5820.64 µs.
    RustyLab ms per call: 5.82 ms.
    
    SciPy (map_batches) µs per call: 18463.09 µs.
    SciPy (map_batches) ms per call: 18.46 ms.
    
    RustyLab is 3.17x quicker.
    
    ---- DIGAMMA ----
    
    RustyLab µs per call: 1971.60 µs.
    RustyLab ms per call: 1.97 ms.
    
    SciPy (map_batches) µs per call: 15328.71 µs.
    SciPy (map_batches) ms per call: 15.33 ms.
    
    RustyLab is 7.77x quicker.
    
    ---- GAMMAINC ----
    
    RustyLab µs per call: 65143.84 µs.
    RustyLab ms per call: 65.14 ms.
    
    SciPy (map_batches) µs per call: 83241.89 µs.
    SciPy (map_batches) ms per call: 83.24 ms.
    
    RustyLab is 1.28x quicker.
    
    ---- GAMMAINCC ----
    
    RustyLab µs per call: 63623.00 µs.
    RustyLab ms per call: 63.62 ms.
    
    SciPy (map_batches) µs per call: 82368.62 µs.
    SciPy (map_batches) ms per call: 82.37 ms.
    
    RustyLab is 1.29x quicker.
    
    ---- GAMMAINCINV ----
    
    RustyLab µs per call: 128510.27 µs.
    RustyLab ms per call: 128.51 ms.
    
    SciPy (map_batches) µs per call: 356493.95 µs.
    SciPy (map_batches) ms per call: 356.49 ms.
    
    RustyLab is 2.77x quicker.
    
    ---- GAMMAINCCINV ----
    
    RustyLab µs per call: 128611.61 µs.
    RustyLab ms per call: 128.61 ms.
    
    SciPy (map_batches) µs per call: 401758.90 µs.
    SciPy (map_batches) ms per call: 401.76 ms.
    
    RustyLab is 3.12x quicker.
    
    ---- BETA ----
    
    RustyLab µs per call: 116751.99 µs.
    RustyLab ms per call: 116.75 ms.
    
    SciPy (map_batches) µs per call: 47200.05 µs.
    SciPy (map_batches) ms per call: 47.20 ms.
    
    RustyLab is 0.40x slower.
    
    ---- LBETA ----
    
    RustyLab µs per call: 16415.57 µs.
    RustyLab ms per call: 16.42 ms.
    
    SciPy (map_batches) µs per call: 50185.44 µs.
    SciPy (map_batches) ms per call: 50.19 ms.
    
    RustyLab is 3.06x quicker.
    
    ---- BETAINC ----
    
    RustyLab µs per call: 64848.98 µs.
    RustyLab ms per call: 64.85 ms.
    
    SciPy (map_batches) µs per call: 267320.80 µs.
    SciPy (map_batches) ms per call: 267.32 ms.
    
    RustyLab is 4.12x quicker.
    
    ---- BETAINCC ----
    
    RustyLab µs per call: 65703.71 µs.
    RustyLab ms per call: 65.70 ms.
    
    SciPy (map_batches) µs per call: 3294816.57 µs.
    SciPy (map_batches) ms per call: 3294.82 ms.
    
    RustyLab is 50.15x quicker.
    
    ---- BETAINCINV ----
    
    RustyLab µs per call: 177471.39 µs.
    RustyLab ms per call: 177.47 ms.
    
    SciPy (map_batches) µs per call: 1134387.10 µs.
    SciPy (map_batches) ms per call: 1134.39 ms.
    
    RustyLab is 6.39x quicker.
    
    ---- BETAINCCINV ----
    
    RustyLab µs per call: 185756.73 µs.
    RustyLab ms per call: 185.76 ms.
    
    SciPy (map_batches) µs per call: 1139589.58 µs.
    SciPy (map_batches) ms per call: 1139.59 ms.
    
    RustyLab is 6.13x quicker.
    
    ---- FACTORIAL ----
    
    RustyLab µs per call: 1812.62 µs.
    RustyLab ms per call: 1.81 ms.
    
    SciPy (map_batches) µs per call: 28172.37 µs.
    SciPy (map_batches) ms per call: 28.17 ms.
    
    RustyLab is 15.54x quicker.
    
    ---- LFACTORIAL ----
    
    RustyLab µs per call: 1561.08 µs.
    RustyLab ms per call: 1.56 ms.
    
    SciPy (map_batches) µs per call: 8374.79 µs.
    SciPy (map_batches) ms per call: 8.37 ms.
    
    RustyLab is 5.36x quicker.
    
    ---- ERF ----
    
    RustyLab µs per call: 10250.80 µs.
    RustyLab ms per call: 10.25 ms.
    
    SciPy (map_batches) µs per call: 13388.14 µs.
    SciPy (map_batches) ms per call: 13.39 ms.
    
    RustyLab is 1.31x quicker.
    
    ---- ERFC ----
    
    RustyLab µs per call: 9614.80 µs.
    RustyLab ms per call: 9.61 ms.
    
    SciPy (map_batches) µs per call: 12821.15 µs.
    SciPy (map_batches) ms per call: 12.82 ms.
    
    RustyLab is 1.33x quicker.
    
    ---- LOGIT ----
    
    RustyLab µs per call: 1677.87 µs.
    RustyLab ms per call: 1.68 ms.
    
    SciPy (map_batches) µs per call: 10464.78 µs.
    SciPy (map_batches) ms per call: 10.46 ms.
    
    RustyLab is 6.24x quicker.
    
    ---- EXPIT ----
    
    RustyLab µs per call: 1355.34 µs.
    RustyLab ms per call: 1.36 ms.
    
    SciPy (map_batches) µs per call: 4734.58 µs.
    SciPy (map_batches) ms per call: 4.73 ms.
    
    RustyLab is 3.49x quicker.
    
    ---- LOG_EXPIT ----
    
    RustyLab µs per call: 1879.01 µs.
    RustyLab ms per call: 1.88 ms.
    
    SciPy (map_batches) µs per call: 13643.18 µs.
    SciPy (map_batches) ms per call: 13.64 ms.
    
    RustyLab is 7.26x quicker.
    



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

    On average, RustyLab is 3.50x quicker than alternative module(s).
    RustyLab was slower in 7 out of 60 individual tests (11.7%).

