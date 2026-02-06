<p align="center">
<img src="./images/banner.jpg" alt="RustyLab" width="100%">
</p>

<p align="center">
  <img src="https://codeberg.org/esuriddick/rustylab/actions/workflows/num_acc_testing.yml/badge.svg" alt="Numerical Accuracy Testing">
  <a href="https://codeberg.org/esuriddick/rustylab/src/branch/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT">
  </a>
</p>
<!--
<p align="center">
![PyPI version](https://img.shields.io/pypi/v/polars)
![License](https://img.shields.io/pypi/l/polars)
</p>
-->

> 🚧 RustyLab is under active development and its functionality is subject to change.

**RustyLab** is a high-performance scientific computing and machine learning library for Python, written entirely in **Rust**.

It aims to unify the core functionality of **SciPy**, **statsmodels**, and **scikit-learn** into a single, cohesive Python library with a strong focus on **speed**, **safety**, and **ergonomics**.

RustyLab is built in Rust and exposed to Python using **PyO3** and **maturin**, combining Rust’s performance with Python’s ease of use.

---

## Why RustyLab?

The Python scientific ecosystem is powerful, but fragmented:

- Numerical routines live in **SciPy**;
- Statistical modelling in **statsmodels**;
- Machine learning in **scikit-learn**;
- Performance is built on a long-evolving foundation of native implementations and Python APIs.

RustyLab takes a different approach:

- **Pure Rust core** - memory safe, fast, and modern;
- **Polars-native data model** - designed for full compatibility with Polars;
- **Unified API** - statistics, optimization, and ML under one roof;
- **Python bindings** - no compromises in usability;
- **Performance by default** - zero-cost abstractions and parallelism;
- **Safe & predictable** - fewer runtime surprises.

## Features

The list below includes all the currently implemented functions and classes per module.

<details>
  <summary><strong>special</strong></summary>
  
  - Gamma (function `gamma`)
  - Natural logarithm of Gamma (function `lgamma`)
  - Lower Incomplete Gamma (function `gammainc`)
  - Upper Incomplete Gamma (function `gammaincc`)
  - Beta (function `beta`)
  - Incomplete Beta (function `betainc`)
  - Factorial (function `factorial`)
  - Error Function (function `erf`)
  - Complementary Error Function (function `erfc`)
</details>

## Planned features

<details>
  <summary><strong>linear_models</strong></summary>

- Ordinary Least Squares (OLS)
- Weighted Least Squares (WLS)
- Generalized Linear Models (GLM)
</details>

<details>
  <summary><strong>stats</strong></summary>

**Discrete distributions**

All distributions will have the following: probability mass function (`pmf`), cumulative distribution function (`cdf`), inverse of the cumulative distribution function (`ppf`) and random variates (`rvs`).

- Binomial
- Poisson
- Uniform

**Continuous distributions**

All distributions will have the following: probability density function (`pdf`), cumulative distribution function (`cdf`), inverse of the cumulative distribution function (`ppf`) and random variates (`rvs`).

- Beta
- Chi-Squared
- F
- Normal
- Student's T
- Uniform
</details>

## Numerical Accuracy Testing

To ensure the highest level of numerical accuracy, all functions in RustyLab are rigorously tested using `pytest` with `pytest.approx`. The tests enforce strict tolerance thresholds:

- Relative tolerance (`rel`): `1e-12`
- Absolute tolerance (`abs`): `1e-15`

These values are chosen to align with the precision limits of `f64` (double-precision) floating-point arithmetic, ensuring that:

1. Rounding errors are accounted for while maintaining high accuracy.
2. Edge cases (e.g., near-zero or very large values) are handled robustly.
3. Consistency with scientific computing standards (e.g., SciPy/NumPy) is maintained.

This approach guarantees that RustyLab’s algorithms deliver **reliable and reproducible results** across diverse applications, from general-purpose computations to high-precision scientific workloads.

The functions/classes presented below considered lower relative and absolute tolerance (i.e., `pytest`'s default values) in specific tests as no issue in the algorithm *per se* was identified, or it was not possible to further improve the accuracy of the results.

<details>
  <summary><strong>special</strong></summary>
  
  - Incomplete Beta (function `betainc`): 3 out of 46 tests (≈6.5%). The implementation of this function makes use of the Soper reduction, which is inherently unstable for large parameters (i.e., it accumulates rounding error, and it is sensitive to cancellation). In order to improve the function's accuracy, a normal-approximation is made for large values of `a` and `b`, but the improvement in accuracy is still insufficient to meet the abovementioned stricter thresholds.
</details>

## Python

### Installation

```bash
pip install rustylab
```

### Usage
```python
import rustylab
from rustylab import stats # Example of importing the module "stats"
stats.binom.pmf(3, 20, 0.1) # Example of using a module's function
```
