"""Page layout for the generated wiki sources.

Everything a doc comment cannot know: which page an item belongs to, in what order,
under which heading, and which Rust file the source-code badge points at. Adding a
function means adding one line here and writing its doc comment in `src/**`; nothing
else in `docs/**` is hand-maintained.
"""

from __future__ import annotations

from dataclasses import dataclass

REPO = "https://codeberg.org/esuriddick/rustylab"
BRANCH = "main"

@dataclass(frozen=True)
class Item:
    """One documented function or class."""

    target: str
    """Dotted path of the object on the built extension, e.g. `rustylab.special.gamma`."""

    src: str
    """Repo-relative Rust file behind it, for the source-code badge."""

    signature: str | None = None
    """Overrides `__text_signature__` where it is not the public spelling.

    `misc.fsum` reports `(iterable)` but the wiki documents it as
    `([x_1, x_2, ..., x_n])`, which says more about what the argument is.
    """

@dataclass(frozen=True)
class Fragment:
    """A body of item sections, included by one or more pages."""

    slug: str
    """Output path under `docs/_generated/`, without the extension."""

    items: tuple[Item, ...]

    heading: str | None = None
    """Fragment-level heading, e.g. ``### Cauchy (`cauchy`)``. `None` for flat modules."""

    heading_src: str | None = None
    """Rust file for the badge under `heading`."""

    item_level: str = "##"
    """Heading level for each item."""

    item_badges: bool = True
    """Whether each item gets its own badge. False when the fragment heading carries one."""

    check_against: str | None = None
    """Committed `.qmd` this fragment must reproduce during the migration (`--check`)."""

@dataclass(frozen=True)
class Section:
    heading: str | None
    fragments: tuple[str, ...]
    """Empty for a heading-only parent, e.g. ``## Optimization`` above its ``###`` sub-sections."""

@dataclass(frozen=True)
class Page:
    """A rendered wiki page. Output is flat: `docs/_generated/<slug>.qmd`."""

    slug: str
    heading: str | None
    sections: tuple[Section, ...]
    index_title: str | None = None
    """Label under *List of Functions/Classes* on Home. `None` keeps it off the index."""

    check_against: str | None = None

# ---------------------------------------------------------------------------#
# ---- FRAGMENTS
# ---------------------------------------------------------------------------#
CONTINUOUS = ("rvs", "pdf", "cdf", "sf", "ppf", "isf",
              "median", "mean", "var", "std", "interval")
DISCRETE = ("rvs", "pmf", "cdf", "sf", "ppf", "isf",
            "median", "mean", "var", "std", "interval")

def _distribution(name: str, title: str, order: tuple[str, ...]) -> Fragment:
    src = f"src/stats/prob_dists/{name}.rs"
    return Fragment(
        slug=f"stats/{name}",
        heading=f"### {title} (`{name}`)",
        heading_src=src,
        item_level="####",
        item_badges=False,
        items=tuple(Item(f"rustylab.stats.{name}.{fn}", src) for fn in order),
    )

DISTRIBUTIONS = (
    _distribution("bernoulli", "Bernoulli", DISCRETE),
    _distribution("binom", "Binomial", DISCRETE),
    _distribution("poisson", "Poisson", DISCRETE),
    _distribution("randint", "Uniform", DISCRETE),
    _distribution("beta", "Beta", CONTINUOUS),
    _distribution("cauchy", "Cauchy", CONTINUOUS),
    _distribution("chi2", "Chi-Squared", CONTINUOUS),
    _distribution("expon", "Exponential", CONTINUOUS),
    _distribution("f", "F", CONTINUOUS),
    _distribution("gamma", "Gamma", CONTINUOUS),
    _distribution("norm", "Normal", CONTINUOUS),
    _distribution("t", "Student's t", CONTINUOUS),
    _distribution("uniform", "Uniform", CONTINUOUS),
)

DISCRETE_SLUGS = ("stats/bernoulli", "stats/binom", "stats/poisson", "stats/randint")
CONTINUOUS_SLUGS = ("stats/beta", "stats/cauchy", "stats/chi2", "stats/expon", "stats/f",
                    "stats/gamma", "stats/norm", "stats/t", "stats/uniform")

_SPECIAL = "src/special"

def _special(slug: str, fns: tuple[str | tuple[str, str], ...]) -> Fragment:
    """One category of `special`. A function lives in `src/special/<fn>.rs`; write
    `("fn", "module")` instead of `"fn"` for one that shares another's file."""
    pairs = ((fn, fn) if isinstance(fn, str) else fn for fn in fns)
    return Fragment(
        slug=f"special/{slug}",
        item_level="###",
        items=tuple(Item(f"rustylab.special.{fn}", f"{_SPECIAL}/{mod}.rs")
                    for fn, mod in pairs),
    )

# Categories, and their order, follow SciPy's `scipy.special` reference page, so each
# new function has an obvious home: add it to the matching tuple, or add a new
# `(heading, _special(...))` pair when its SciPy category is not here yet.
SPECIAL = (
    ("## Raw Statistical Functions", _special("statistical", (
        "logit", "expit", "log_expit",
    ))),
    ("## Gamma and Related Functions", _special("gamma", (
        "gamma", "lgamma", "digamma",
        "gammainc", "gammaincc", "gammaincinv", "gammainccinv",
        "beta", "lbeta",
        "betainc", "betaincc", "betaincinv", "betainccinv",
    ))),
    ("## Error Function and Fresnel Integrals", _special("error", (
        "erf", "erfc",
    ))),
    ("## Other Special Functions", _special("other", (
        "factorial", "lfactorial",
    ))),
)

FRAGMENTS: tuple[Fragment, ...] = DISTRIBUTIONS + tuple(frag for _, frag in SPECIAL) + (
    Fragment(
        slug="stats/descriptive",
        item_level="###",
        items=tuple(Item(f"rustylab.stats.{fn}", "src/stats/descriptive/reductions.rs")
                    for fn in ("len", "sum", "mean", "var", "std",
                               "quantile", "median", "min", "max")),
    ),
    Fragment(
        slug="stats/ttest_1samp",
        item_level="###",
        items=(Item("rustylab.stats.ttest_1samp", "src/stats/hypothesis_testing/ttest_1samp.rs"),),
    ),
    Fragment(
        slug="integrate/common",
        items=(
            Item("rustylab.integrate.IntegrationWarning", "src/pyerr.rs",
                 signature="()"),
        ),
    ),
    Fragment(
        slug="integrate/functions",
        item_level="###",
        items=(
            Item("rustylab.integrate.quad", "src/integrate/quad.rs"),
            Item("rustylab.integrate.quad_vec", "src/integrate/quad_vec.rs"),
            Item("rustylab.integrate.QuadVecResult", "src/integrate/results.rs",
                 signature="()"),
            Item("rustylab.integrate.dblquad", "src/integrate/multi.rs"),
            Item("rustylab.integrate.tplquad", "src/integrate/multi.rs"),
            Item("rustylab.integrate.nquad", "src/integrate/multi.rs"),
            Item("rustylab.integrate.fixed_quad", "src/integrate/fixed_quad.rs"),
            Item("rustylab.integrate.lebedev_rule", "src/integrate/lebedev/mod.rs"),
            Item("rustylab.integrate.tanhsinh", "src/integrate/tanhsinh.rs"),
            Item("rustylab.integrate.TanhSinhResult", "src/integrate/results.rs",
                 signature="()"),
            Item("rustylab.integrate.cubature", "src/integrate/cubature.rs"),
            Item("rustylab.integrate.CubatureResult", "src/integrate/results.rs",
                 signature="()"),
            Item("rustylab.integrate.CubatureRegion", "src/integrate/results.rs",
                 signature="()"),
        ),
    ),
    Fragment(
        slug="integrate/samples",
        item_level="###",
        items=tuple(Item(f"rustylab.integrate.{fn}", "src/integrate/sampled.rs")
                    for fn in ("trapezoid", "cumulative_trapezoid", "simpson",
                               "cumulative_simpson", "romb", "newton_cotes")),
    ),
    Fragment(
        slug="integrate/summation",
        item_level="###",
        items=(
            Item("rustylab.integrate.nsum", "src/integrate/nsum.rs"),
            Item("rustylab.integrate.NsumResult", "src/integrate/results.rs",
                 signature="()"),
        ),
    ),
    Fragment(
        slug="integrate/ode",
        item_level="###",
        items=(
            Item("rustylab.integrate.solve_ivp", "src/integrate/ode/ivp.rs"),
            Item("rustylab.integrate.OdeResult", "src/integrate/ode/ivp.rs", signature="()"),
            Item("rustylab.integrate.RK23", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.RK45", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.DOP853", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.Radau", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.BDF", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.LSODA", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.OdeSolver", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.DenseOutput", "src/integrate/ode/solver.rs"),
            Item("rustylab.integrate.OdeSolution", "src/integrate/ode/solver.rs"),
        ),
    ),
    Fragment(
        slug="integrate/bvp",
        item_level="###",
        items=(
            Item("rustylab.integrate.solve_bvp", "src/integrate/bvp/python.rs"),
            Item("rustylab.integrate.BvpResult", "src/integrate/bvp/python.rs", signature="()"),
            Item("rustylab.integrate.BvpSolution", "src/integrate/bvp/python.rs", signature="()"),
        ),
    ),
    Fragment(
        slug="misc",
        items=(
            Item("rustylab.misc.fsum", "src/misc/fsum.rs",
                 signature="([x_1, x_2, ..., x_n])"),
            Item("rustylab.misc.Fsum", "src/misc/fsum.rs", signature="()"),
        ),
    ),
    Fragment(
        slug="optimize/common",
        items=(
            Item("rustylab.optimize.OptimizeResult", "src/optimize/results.rs",
                 signature="()"),
            Item("rustylab.optimize.OptimizeWarning", "src/pyerr.rs",
                 signature="()"),
        ),
    ),
    Fragment(
        slug="optimize/local",
        item_level="####",
        items=(
            Item("rustylab.optimize.minimize", "src/optimize/minimize.rs"),
            Item("rustylab.optimize.Bounds", "src/optimize/bounds.rs"),
        ),
    ),
    Fragment(
        slug="optimize/scalar_roots",
        item_level="####",
        items=(
            Item("rustylab.optimize.root_scalar", "src/optimize/root_scalar.rs"),
            Item("rustylab.optimize.bisect", "src/optimize/bisect.rs"),
            Item("rustylab.optimize.brentq", "src/optimize/brentq.rs"),
            Item("rustylab.optimize.brenth", "src/optimize/brentq.rs"),
            Item("rustylab.optimize.ridder", "src/optimize/ridder.rs"),
            Item("rustylab.optimize.toms748", "src/optimize/toms748.rs"),
            Item("rustylab.optimize.newton", "src/optimize/newton.rs"),
            Item("rustylab.optimize.fixed_point", "src/optimize/fixed_point.rs"),
            Item("rustylab.optimize.RootResults", "src/optimize/results.rs",
                 signature="()"),
        ),
    ),
    Fragment(
        slug="optimize/hessian_approx",
        item_level="####",
        items=(
            Item("rustylab.optimize.LbfgsInvHessProduct", "src/optimize/results.rs",
                 signature="()"),
        ),
    ),
)

# ---------------------------------------------------------------------------#
# ---- PAGES
# ---------------------------------------------------------------------------#
PAGES: tuple[Page, ...] = (
    Page(
        "integrate",
        "# Module integrate",
        (
            Section(None, ("integrate/common",)),
            Section("## Integrating Functions, Given Function Object", ("integrate/functions",)),
            Section("## Integrating Functions, Given Fixed Samples", ("integrate/samples",)),
            Section("## Summation", ("integrate/summation",)),
            Section("## Solving Initial Value Problems", ("integrate/ode",)),
            Section("## Solving Boundary Value Problems", ("integrate/bvp",)),
        ),
        index_title="integrate",
    ),
    Page("misc", "# Module misc", (Section(None, ("misc",)),),
         index_title="misc", check_against="misc.qmd"),
    Page(
        "optimize",
        "# Module optimize",
        (
            Section(None, ("optimize/common",)),
            Section("## Optimization", ()),
            Section("### Local (Multivariate) Optimization", ("optimize/local",)),
            Section("## Root Finding", ()),
            Section("### Scalar Functions", ("optimize/scalar_roots",)),
            Section("## Utilities", ()),
            Section("### Hessian Approximation", ("optimize/hessian_approx",)),
        ),
        index_title="optimize",
        check_against="optimize.qmd",
    ),
    Page(
        "special",
        "# Module special",
        tuple(Section(heading, (frag.slug,)) for heading, frag in SPECIAL),
        index_title="special",
    ),
    Page(
        "stats",
        "# Module stats",
        (
            Section("## Descriptive Statistics", ("stats/descriptive",)),
            Section("## Discrete Distributions", DISCRETE_SLUGS),
            Section("## Continuous Distributions", CONTINUOUS_SLUGS),
            Section("## Hypothesis Testing", ("stats/ttest_1samp",)),
        ),
        index_title="stats",
    ),
) + tuple(
    # One flat page per distribution, so the wiki keeps its per-distribution entries
    # without subfolders. This is what removes step 5.4 from RELEASING.md.
    Page(slug=frag.slug.split("/")[-1], heading=None,
         sections=(Section(None, (frag.slug,)),),
         check_against=f"{frag.slug}.qmd")
    for frag in DISTRIBUTIONS
) + (
    Page("descriptive", None, (Section(None, ("stats/descriptive",)),)),
    Page("ttest_1samp", None, (Section(None, ("stats/ttest_1samp",)),),
         check_against="stats/ttest_1samp.qmd"),
)

# ---------------------------------------------------------------------------#
# ---- CONTRACT
# ---------------------------------------------------------------------------#
KNOWN_SECTIONS = (
    "Description",
    "Mathematical Definition",
    "Arguments",
    "Methods",
    "Returns",
    "Notes",
    "Examples",
    "Polars",
    "Expression",
    "References",
)
"""Sections the renderer understands. Anything else is a typo and fails the contract test."""

REQUIRED_SECTIONS = ("Returns", "Examples", "References")
"""Sections every documented item must carry. `Arguments` is required only when the
signature is non-empty; `Mathematical Definition` is not required (`Fsum` has none)."""

DOCTEST_SKIP: frozenset[str] = frozenset()
"""Targets whose `## Examples` block is not reproducible under doctest.

Add a dotted path here only with a comment saying why: a `random_state`-free draw, a
timing-dependent repr, a platform-dependent last digit.
"""

INDEX_GROUPS = {
    "stats": (
        ("Descriptive Statistics", ("stats/descriptive",)),
        ("Discrete Distributions", DISCRETE_SLUGS),
        ("Continuous Distributions", CONTINUOUS_SLUGS),
        ("Hypothesis Testing", ("stats/ttest_1samp",)),
    ),
}
"""Home-index groupings that differ from the page's own sections.

Any page not listed here is grouped in the index exactly as its `Section`s group the
page, so `integrate`, `optimize` and `special` need no entry. `stats` does, because its
entries link to the per-distribution and per-topic pages rather than to `stats.md`."""

def fragment(slug: str) -> Fragment:
    for frag in FRAGMENTS:
        if frag.slug == slug:
            return frag
    raise KeyError(f"no fragment with slug {slug!r}")

def all_items() -> tuple[Item, ...]:
    return tuple(item for frag in FRAGMENTS for item in frag.items)
