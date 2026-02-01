# Contributing to RustyLab

## Getting Help
Something is not working as you expected? Is there a feature that you would like to see implemented, but you don't know how to do it? Head to the [Issues Page](https://codeberg.org/esuriddick/rustylab/issues) and submit it! I kindly ask you to include one of the following tags in your issue title:

* **FEATURE**: you would like to share an idea for a new feature or to change/improve an existing one;
* **BUG**: you have obtained a result in a function and/or class that is not aligned with your expectations;
* **HELP**: use this tag if it does not fall into any of the above categories.

Example of titles:
```bash
[FEATURE] Generalized Linear Models
[BUG] Function special.factorial is not returning the correct value
[HELP] How to install RustyLab in Python?
```

## Propose your own code

### Prerequisites

* **Python:** 3.12 or higher
* **Rust:** 1.92.0 or higher

### Optional Prerequisite(s)

* **Python Package Manager:** [uv](https://docs.astral.sh/uv/)
* **IDE:** [Positron](https://positron.posit.co/)

### Quick setup
1. **Clone the repository**:
```bash
git clone https://codeberg.org/esuriddick/rustylab.git
cd rustylab
```

2. **Set up the required virtual environments**

There are three virtual environments, namely:

* **Development** (`./requirements.txt`), which includes `maturin` (essential for building and packaging Rust-based Python extensions).
* **Benchmarking** (`./benchmarks/requirements-benchmarking.txt`), which includes all required Python packages to run the benchmarking exercises.
* **Testing** (`./tests/requirements-testing.txt`), which includes all required Python packages to assess the numerical accuracy of RustyLab's functions and classes.

Please be aware that you do not need to install the Testing virtual environment, since it is run automatically by [Codeberg](https://codeberg.org/) when pushing to the `main` branch, or when a pull request is merged.

If you have installed `uv` and your Terminal is already in your cloned repository, simply type the following to install the Development virtual environment:
```bash
uv venv
uv pip install -r requirements.txt 
```

If you have installed `uv` and your Terminal is already in your cloned repository, simply type the following to install the Benchmarking virtual environment:
```bash
cd benchmarks
uv venv
uv pip install -r requirements-benchmarking.txt
```

### Development Workflow
Please respect the structure already in place and only create new modules if strictly necessary. RustyLab aims to ensure alignment with existing and popular Python packages (i.e., SciPy, scikit-learn, statsmodels, etc.).

Once you have developed your function(s) and/or class(es), ensure that you are also providing proper documentation concerning it to enable a third party to review your code, understand the process and results, and develop benchmarks and tests over the function(s) and/or class(es) that you developed.

If you want to debug your function(s) and/or class(es) prior to submission, be sure to build RustyLab's Python Package using the Development virtual environment, so that you are able to import RustyLab in Python via this virtual environment as well:
```bash
source .venv/bin/activate # Linux / macOS
.\.venv\Scripts\activate  # Windows
maturin develop
```

## Commit Guidelines
Commits are recommended to follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/). Please consider the following examples:
```bash
docs: documentation only changes
feat: a new feature is introduced
fix: a bug is fixed
perf: code change that improves performance
refactor: code change that neither fixes a bug nor adds a feature
style: changes that do not affect the meaning of the code (whitespace, formatting, missing semi-colons, etc.)
test: add missing tests or correcting existing tests
```

## Licence of contributions
By contributing, you agree that your contributions will be licensed under the [MIT licence](https://opensource.org/license/MIT).