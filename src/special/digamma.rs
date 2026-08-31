//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast1, broadcast1_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use core::f64::{EPSILON, NAN, INFINITY, NEG_INFINITY};
use crate::constants::PIOV4;

//-----------------------------------------------------------------------------#
// ---- DIGAMMA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
// The Cody-Strecok-Thacher rational Chebyshev evaluation, valid for every x this crate
// hands it. `lbeta_dd` calls it directly to skip the validation it has already done.
pub fn digamma_pos(x: f64) -> f64 {
    /* ---------------------------------------------------------------------

    *                 Evaluation of the Digamma function psi(x)

    *                           -----------

    *     Psi(xx) is assigned the value 0 when the digamma function cannot
    *     be computed.

    *     The main computation involves evaluation of rational Chebyshev
    *     approximations published in Math. Comp. 27, 123-127(1973) by
    *     Cody, Strecok and Thacher. */

    /* --------------------------------------------------------------------- */
    /*     Psi was written at Argonne National Laboratory for the FUNPACK */
    /*     package of special function subroutines. Psi was modified by */
    /*     A.H. Morris (NSWC). */
    /* --------------------------------------------------------------------- */

    /* Error return. */
    const L_ERR: f64 = 0.0;

    /* dx0 = zero of psi() to extended precision */
    const DX0: f64 = 1.461632144968362341262659542325721325;

    /* --------------------------------------------------------------------- */
    /*     COEFFICIENTS FOR RATIONAL APPROXIMATION OF */
    /*     PSI(X) / (X - X0),  0.5 <= X <= 3. */
    const P1: [f64; 7] = [
        0.0089538502298197,
        4.77762828042627,
        142.441585084029,
        1186.45200713425,
        3633.51846806499,
        4138.10161269013,
        1305.60269827897
    ];
    const Q1: [f64; 6] = [
        44.8452573429826,
        520.752771467162,
        2210.0079924783,
        3641.27349079381,
        1908.310765963,
        6.91091682714533e-6
    ];
    /* --------------------------------------------------------------------- */

    /* --------------------------------------------------------------------- */
    /*     COEFFICIENTS FOR RATIONAL APPROXIMATION OF */
    /*     PSI(X) - LN(X) + 1 / (2*X),  X > 3. */
    const P2: [f64; 4] = [
        -2.12940445131011,
        -7.01677227766759,
        -4.48616543918019,
        -0.648157123766197
    ];
    const Q2: [f64; 4] = [
        32.2703493791143,
        89.2920700481861,
        54.6117738103215,
        7.77788548522962
    ];
    /* --------------------------------------------------------------------- */

    let mut x: f64 = x;
    let mut m: i32;
    let mut n: i32;
    let mut nq: i32;
    let mut w: f64;
    let z: f64;
    let mut den: f64;
    let mut aug: f64;
    let mut sgn: f64;
    let xmx0: f64;
    let xmax1: f64;
    let mut upper: f64;
    let xsmall: f64;

    /* --------------------------------------------------------------------- */
    /*     MACHINE DEPENDENT CONSTANTS ... */
    /* --------------------------------------------------------------------- */
    // NOTE: `bratio` computes this as min(ipmpar(3), 1/spmpar(1)), and ipmpar(3) is INT_MAX
    // - so the min never fires and the cutoff lands at 2.1e9, not the 2^52 the comment
    // above intends. Everything past it returns a flat ln(x) with the -1/(2x) term
    // dropped: 1.1e-11 relative at the cutoff, and 1.08e-11 across 1e9..1e13 against
    // 60-digit mpmath. `apser` is insulated only because it stops calling this at 9e13.
    // `lbeta_dd`'s argument correction is not, so the intended constant is used here.
    xmax1 = 1.0 / EPSILON; // 2^52

    /* --------------------------------------------------------------------- */
    /*        XSMALL = ABSOLUTE ARGUMENT BELOW WHICH PI*COTAN(PI*X) */
    /*                 MAY BE REPRESENTED BY 1/X. */
    xsmall = 1e-9;
    /* --------------------------------------------------------------------- */
    aug = 0.0;

    if x < 0.5 {
        /* --------------------------------------------------------------------- */
        /*     X < 0.5,  USE REFLECTION FORMULA */
        /*     PSI(1-X) = PSI(X) + PI * COTAN(PI*X) */
        /* --------------------------------------------------------------------- */
        if x.abs() <= xsmall {
            if x == 0.0 {
                return L_ERR;
            }
            /* ---------------------------------------------------------------------
            */
            /*     0 < |X| <= XSMALL.  USE 1/X AS A SUBSTITUTE */
            /*     FOR  PI*COTAN(PI*X) */
            /* ---------------------------------------------------------------------
            */
            aug = -1.0 / x;
        } else { /* |x| > xsmall */
            /* ---------------------------------------------------------------------
            */
            /*     REDUCTION OF ARGUMENT FOR COTAN */
            /* ---------------------------------------------------------------------
            */
            /* L100: */
            w = -x;
            sgn = PIOV4;
            if w <= 0.0 {
                w = -w;
                sgn = -sgn;
            }
            /* ---------------------------------------------------------------------
            */
            /*     MAKE AN ERROR EXIT IF |X| >= XMAX1 */
            /* ---------------------------------------------------------------------
            */
            if w >= xmax1 {
                return L_ERR;
            }
            nq = w as i32;
            w -= nq as f64;
            nq = (w * 4.0) as i32;
            w = (w - nq as f64 * 0.25) * 4.0;
            /* ---------------------------------------------------------------------
            */
            /*     W IS NOW RELATED TO THE FRACTIONAL PART OF  4. * X. */
            /*     ADJUST ARGUMENT TO CORRESPOND TO VALUES IN FIRST */
            /*     QUADRANT AND DETERMINE SIGN */
            /* ---------------------------------------------------------------------
            */
            n = nq / 2;
            if n + n != nq {
                w = 1. - w;
            }
            z = PIOV4 * w;
            m = n / 2;
            if m + m != n {
                sgn = -sgn;
            }
            /* ---------------------------------------------------------------------
            */
            /*     DETERMINE FINAL VALUE FOR  -PI*COTAN(PI*X) */
            /* ---------------------------------------------------------------------
            */
            n = (nq + 1) / 2;
            m = n / 2;
            m += m;
            if m == n {
                /* ---------------------------------------------------------------------
                */
                /*     CHECK FOR SINGULARITY */
                /* ---------------------------------------------------------------------
                */
                if z == 0.0 {
                    return L_ERR;
                }
                /* ---------------------------------------------------------------------
                */
                /*     USE COS/SIN AS A SUBSTITUTE FOR COTAN, AND */
                /*     SIN/COS AS A SUBSTITUTE FOR TAN */
                /* ---------------------------------------------------------------------
                */
                aug = sgn * (z.cos() / z.sin() * 4.0);
            } else { /* L140: */
                aug = sgn * (z.sin() / z.cos() * 4.0);
            }
        }
        x = 1.0 - x;
    }

    /* L200: */
    if x <= 3.0 {
        /* --------------------------------------------------------------------- */
        /*     0.5 <= X <= 3. */
        /* --------------------------------------------------------------------- */
        den = x;
        upper = P1[0] * x;

        for i in 1..=5 {
            den = (den + Q1[i - 1]) * x;
            upper = (upper + P1[i]) * x;
        }

        den = (upper + P1[6]) / (den + Q1[5]);
        xmx0 = x - DX0;
        return den * xmx0 + aug;
    }

    /* --------------------------------------------------------------------- */
    /*     IF X >= XMAX1, PSI = LN(X) */
    /* --------------------------------------------------------------------- */
    if x < xmax1 {
        /* --------------------------------------------------------------------- */
        /*     3. < X < XMAX1 */
        /* --------------------------------------------------------------------- */
        w = 1.0 / (x * x);
        den = w;
        upper = P2[0] * w;

        for i in 1..=3 {
            den = (den + Q2[i - 1]) * w;
            upper = (upper + P2[i]) * w;
        }
        aug = upper / (den + Q2[3]) - 0.5 / x + aug;
    }
    return aug + x.ln();
}

pub fn digamma(x: f64) -> PMFResult<f64> {
    // Input(s)
    if x < 0.0 {
        return Err(PMFError::value("Parameter 'x' must be >= 0.0."));
    }
    if x.is_nan() {
        return Ok(NAN)
    }
    if x == 0.0 {
        // SciPy answers -inf at +0 and +inf at -0; the sign is the only thing that
        // distinguishes the two sides of the pole.
        return Ok(if x.is_sign_negative() { INFINITY } else { NEG_INFINITY })
    }
    if x.is_infinite() {
        return Ok(INFINITY)
    }

    // Engine
    let result: f64 = digamma_pos(x);

    // Output
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Digamma [digamma]
/// Computes the digamma function — the logarithmic derivative of the Gamma function — for
/// real-valued input `x >= 0`. The implementation evaluates the rational Chebyshev
/// approximations published in *Math. Comp.* 27, 123–127 (1973) by Cody, Strecok and
/// Thacher, written for FUNPACK at Argonne National Laboratory and modified by A. H. Morris
/// (NSWC).
///
/// ## Mathematical Definition
/// The function `digamma(x)` is defined as:
///
/// ![digamma(x)](https://latex.codecogs.com/svg.image?%20%5Cpsi(x)=%5Cfrac%7Bd%7D%7Bdx%7D%5Cln%5CGamma(x)=%5Cfrac%7B%5CGamma'(x)%7D%7B%5CGamma(x)%7D)
///
/// ## Arguments
/// * `x` — Input value of type `f64`.
///
/// ## Returns
/// The value of the digamma function at `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.digamma(0.5)
/// -1.9635100260214189
/// 
/// >>> sp.digamma(5)
/// 1.5061176684318005
/// 
/// >>> sp.digamma(20)
/// 2.9705239922421494
/// ```
///
/// ## References
/// * [Digamma Function](https://en.wikipedia.org/wiki/Digamma_function)
/// * [Gamma Function](https://en.wikipedia.org/wiki/Gamma_function)
/// * [Chebyshev Approximations for the Psi Function](https://doi.org/10.1090/S0025-5718-1973-0326986-3)
/// * [Handbook of Mathematical Functions](https://personal.math.ubc.ca/~cbm/aands)
#[pyfunction(name = "digamma")]
pub fn digamma_py(py: Python<'_>, x: Arg<f64>) -> PyResult<Py<PyAny>> {
    broadcast1(py, x, digamma)
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[polars_expr(output_type = Float64)]
fn special_digamma_expr(inputs: &[Series]) -> PolarsResult<Series> {
    broadcast1_series(inputs[0].name().as_str(), &inputs[0], digamma)
}
