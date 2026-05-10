# Contributing to RustyLab
Thank you for your interest in contributing to RustyLab! Contributions of all kinds are welcome — whether you want to report an issue, propose a feature, improve documentation, or submit code.

## Getting Help
Something is not working as expected? Is there a feature you would like to see implemented but are unsure how to approach it? Please head to the [Issues Page](https://codeberg.org/esuriddick/rustylab/issues) and open an issue.

When creating an issue, please include one of the following tags in the title:

- **FEATURE** — propose a new feature or an improvement to an existing one.
- **BUG** — report unexpected or incorrect behaviour.
- **HELP** — ask a question that does not fit the categories above.

Examples:

```bash
[FEATURE] Generalized Linear Models
[BUG] Function special.factorial is not returning the correct value
[HELP] How to install RustyLab in Python?
```

## Propose your own code

### Prerequisites

* **Python:** 3.12 or higher
* **Rust:** 1.92.0 or higher

### Optional Tools

* **Python package manager:** [uv](https://docs.astral.sh/uv/)
* **IDE:** [Positron](https://positron.posit.co/)

### Quick setup
1. **Clone the repository**:
```bash
git clone https://codeberg.org/esuriddick/rustylab.git
cd rustylab
```

2. **Set up the required virtual environments**

There are three virtual environments, namely:

* **Development** (`./requirements.txt`) — includes `maturin` for building and packaging Rust-based Python extension.
* **Benchmarking** (`./benchmarks/requirements-benchmarking.txt`) — includes packages required for benchmarking.
* **Testing** (`./tests/requirements-testing.txt`) — includes packages used for numerical accuracy tests.

If you use `uv`, you can create the Development environment with:
```bash
uv venv
uv pip install -r requirements.txt 
```

To set up the Benchmarking environment:
```bash
cd benchmarks
uv venv
uv pip install -r requirements-benchmarking.txt
```

To set up the Testing environment:
```bash
cd ../ # To return to the repository's root folder
cd tests
uv venv
uv pip install -r requirements-testing.txt
```

### Development Workflow
Please follow the existing project structure and create new modules only when necessary. RustyLab aims to maintain conceptual alignment with established Python libraries such as SciPy, scikit-learn, and statsmodels.

When adding new functions or classes:

- Provide clear documentation, so others can understand and review your work.
- Ensure your implementation is testable.
- Include benchmarks and tests where appropriate.

To debug your work before submission, build the RustyLab Python package using the Development environment:
```bash
source .venv/bin/activate # Linux / macOS
.\.venv\Scripts\activate  # Windows
maturin develop --release --strip
```

This allows you to import and test RustyLab directly from your local environment.

### Commit Guidelines
Commits should follow the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) specification. Examples:
```
docs: documentation only changes
feat: a new feature is introduced
fix: a bug is fixed
perf: code change that improves performance
refactor: code change that neither fixes a bug nor adds a feature
style: changes that do not affect the meaning of the code (whitespace, formatting, missing semi-colons, etc.)
test: add missing tests or correcting existing tests
```

### Licence of contributions
By contributing, you agree that your contributions will be licensed under the [MIT licence](https://opensource.org/license/MIT).