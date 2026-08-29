//-----------------------------------------------------------------------------#
// ---- CRATES (PYTHON)
//-----------------------------------------------------------------------------#
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use crate::pyerr::{PMFError, PMFResult};
use crate::utils::{Arg, broadcast3, broadcast3_series};

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use polars::prelude::*;
use serde::Deserialize;
use core::f64::{EPSILON, MAX, MIN_POSITIVE, NAN, NEG_INFINITY, consts::LN_2, consts::LOG10_2};
use crate::constants::{TWO_OVER_SQRT_PI, LN_TWO_OVER_SQRT_PI, SQRT_PI, LN_SQRT_2PI, ONE_OVER_SQRT_2PI, PIOV4, TWO_POWER_MINUS_3_OVER_TWO, ONE_OVER_SQRT_PI};
use crate::utils::{two_sum, two_prod, betainc_engine, dd_add, dd_div, dd_ln, dd_mul, dd_neg, dd_sub};
use crate::special::{lbeta::lbeta, lbeta::lbeta_dd, erf::erf, erfc::erfc};

//-----------------------------------------------------------------------------#
// ---- INCOMPLETE BETA FUNCTION
//-----------------------------------------------------------------------------#

// RUST
//-----------------------------------------------------------------------------#
const ML_NEGINF: f64 = NEG_INFINITY;
const M_LN_SQRT_2PI: f64 = LN_SQRT_2PI;
const M_LOG10_2: f64 = LOG10_2;
const M_SQRT_PI: f64 = SQRT_PI;

fn r_log1_exp(x: f64) -> f64 {
    if x > -LN_2 {
        (-(x).exp_m1()).ln()
    } else {
        (1.0 - x.exp()).ln_1p()
    }
}

/// Based on d1mach.f90.
/// https://github.com/certik/fortran-utils/blob/master/src/legacy/amos/d1mach.f90.
fn d1mach(i: i32) -> f64 {
    match i {
        1 => MIN_POSITIVE,
        2 => MAX,
        3 => 0.5 * EPSILON,
        4 => EPSILON,
        5 => M_LOG10_2,
        _ => 0.0,
    }
}

fn i1mach(i: i32) -> f64 {
    match i {
        1 => 5.0,
        2 => 6.0,
        3 => 0.0,
        4 => 0.0,
        5 => (std::mem::size_of::<i32>() * 8) as f64,
        6 => (std::mem::size_of::<i32>() / std::mem::size_of::<u8>()) as f64,
        7 => 2.0,
        8 => (std::mem::size_of::<i32>() * 8 - 1) as f64,
        9 => i32::MAX as f64,
        10 => f32::RADIX as f64,
        11 => f32::MANTISSA_DIGITS as f64,
        12 => f32::MIN_EXP as f64,
        13 => f32::MAX_EXP as f64,
        14 => f64::MANTISSA_DIGITS as f64,
        15 => f64::MIN_EXP as f64,
        16 => f64::MAX_EXP as f64,
        _ => 0.0,
    }
}

fn r_d_0(log_p: bool) -> f64 {
    if log_p {
        ML_NEGINF
    } else {
        0.0
    }
}

fn r_d_1(log_p: bool) -> f64 {
    if log_p {
        0.0
    } else {
        1.0
    }
}

fn r_d_exp(log_p: bool, x: f64) -> f64 {
    if log_p {
        x
    } else {
        x.exp()
    }
}

fn fmax2(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        x + y
    } else if x < y {
        y
    } else {
        x
    }
}

fn logspace_add(logx: f64, logy: f64) -> f64 {
    return fmax2(logx, logy) + (- (logx - logy).abs()).exp().ln_1p();
}

fn l_end(w: &mut f64, w1: &mut f64, do_swap: bool) {
    if do_swap {
        let t: f64 = *w;
        *w = *w1;
        *w1 = t;
    }
}

fn l_end_from_w(w: &mut f64, w1: &mut f64, do_swap: bool, log_p: bool) {
    if log_p {
        *w1 = (-*w).ln_1p();
        *w = w.ln();
    } else {
        *w1 = 0.5 - *w + 0.5;
    }
    return l_end(w, w1, do_swap);
}

fn l_end_from_w1(w: &mut f64, w1: &mut f64, do_swap: bool, log_p: bool) {
    if log_p {
        *w = (-*w1).ln_1p();
        *w1 = w1.ln();
    } else {
        *w = 0.5 - *w1 + 0.5;
    }
    return l_end(w, w1, do_swap);
}

fn l_end_from_w1_log(w: &mut f64, w1: &mut f64, do_swap: bool, log_p: bool) {
    // *w1 = log(w1) already; w = 1 - w1  ==> log(w) = log(1 - w1) = log(1 - exp(*w1))
    if log_p {
        *w = r_log1_exp(*w1);
    } else {
        *w = -(*w1).exp_m1(); // 1 - exp(*w1)
        *w1 = w1.exp();
    }
    return l_end(w, w1, do_swap);
}

fn bpser(a: f64, b: f64, x: f64, eps: f64, log_p: bool) -> f64 {
    /* -----------------------------------------------------------------------
   * Power Series expansion for evaluating I_x(a,b) when
   *	       b <= 1 or b*x <= 0.7.   eps is the tolerance used.
   * NB: if log_p is true, also use it if   (b < 40  & lambda > 650)
   * ----------------------------------------------------------------------- */

    if x == 0.0 {
        return r_d_0(log_p);
    }

    /* ----------------------------------------------------------------------- */
    /*	      Compute the factor  x^a/(a*Beta(a,b)) */
    /* ----------------------------------------------------------------------- */
    let mut ans: f64;
    let a0: f64 = a.min(b);

    // a0 >= 1
    if a0 >= 1.0 {
        let z: f64 = a.mul_add(x.ln(), -lbeta(a, b).unwrap());

        if log_p {
            ans = z - a.ln();
        }

        // The exponent is the whole answer here: `exp` turns an absolute error in `z` into
        // a relative error in the result, and a `z` held in one f64 carries |z|·eps/2 of
        // representation error before `exp` is ever called. The deep beta tails - every F,
        // t or chi-squared p-value worth quoting - reach |z| ~ 500 and pay for it:
        // 7.8e-14 at a = b = 20, x = 1e-8, where the pair below costs 1.5e-16.
        //
        // Re-forming `z` as a pair costs three `lgamma_dd` and one `dd_ln`, so it is only
        // paid where it buys more than an ulp. Below |z| = 8 the single f64 is already
        // within ~4 ulp and the cheap spelling stands - which is most of the domain, and
        // all of the mid-range where `bpser` is called in bulk.
        else if z.abs() <= 8.0 {
            ans = z.exp() / a;
        } else {
            let (hi, lo): (f64, f64) = dd_sub(dd_mul((a, 0.0), dd_ln((x, 0.0))), lbeta_dd(a, b));
            let e: f64 = hi.exp();

            // Underflow or overflow: the residual is worth less than an ulp of a subnormal,
            // and folding it back into the exponent is the only way to keep the leading
            // digits. Mirrors the safeguard in `chi2::pdf`.
            ans = if e > MIN_POSITIVE && e.is_finite() {
                e.mul_add(lo, e) / a // e·(1 + lo) = exp(hi + lo)
            } else {
                (hi + lo).exp() / a
            };
        }

    // a0 <=1
    } else {
        let mut b0: f64 = a.max(b);

        // a0 <= 1 and b0 < 8
        if b0 < 8.0 {
            if b0 <= 1.0 { /*	 ------	 a0 < 1	 and  b0 <= 1  ------ */
                if log_p {
                    ans = a * x.ln();
                } else {
                    ans = x.powf(a);
                    if ans == 0.0 { /* once underflow, always underflow .. */
                        return ans;
                    }
                }
                let apb: f64 = a + b;
                let z: f64 = if apb > 1.0 {
                    let u: f64 = a + b - 1.0;
                    (gam1(u) + 1.0) / apb
                } else {
                    gam1(apb) + 1.0
                };
                let c: f64 = (gam1(a) + 1.0) * (gam1(b) + 1.0) / z;
                if log_p { /* FIXME ? -- improve quite a bit for c ~= 1 */
                    ans += (c * (b / apb)).ln();
                } else {
                    ans *= c * (b / apb);
                }
            } else { /* 	------	a0 < 1 < b0 < 8	 ------ */
                let mut u: f64 = gamln1(a0);
                let m: i32 = (b0 - 1.0) as i32;
                if m >= 1 {
                    let mut c: f64 = 1.0;
                    for _ in 1..=m {
                        b0 -= 1.0;
                        c *= b0 / (a0 + b0);
                    }
                    u += c.ln();
                }
                let z: f64 = a * x.ln() - u;
                b0 -= 1.0; // => b0 in (0, 7)
                let apb: f64 = a0 + b0;
                let t: f64 = if apb > 1.0 {
                    let u: f64 = a0 + b0 - 1.0;
                    (gam1(u) + 1.0) / apb
                } else {
                    gam1(apb) + 1.0
                };
                if log_p { /* FIXME? potential for improving log(t) */
                    ans = z + (a0 / a).ln() + gam1(b0).ln_1p() - t.ln();
                } else {
                    ans = z.exp() * (a0 / a) * (gam1(b0) + 1.0) / t;
                }
            }

        } else { /* 		------  a0 < 1 < 8 <= b0  ------ */
            let u: f64 = gamln1(a0) + algdiv(a0, b0);
            let z: f64 = a.mul_add(x.ln(), -u);
            if log_p {
                ans = z + (a0 / a).ln();
            } else {
                ans = a0 / a * z.exp();
            }
        }
    }

    if ans == r_d_0(log_p) || (!log_p && a <= eps * 0.1) {
        return ans;
    }

    /* ----------------------------------------------------------------------- */
    /*		       COMPUTE THE SERIES */
    /* ----------------------------------------------------------------------- */
    let tol: f64 = eps / a;
    let mut n: f64 = 0.0;
    let mut sum: f64 = 0.0;
    let mut c: f64 = 1.0;
    let mut w: f64;
    loop { // sum is alternating as long as n < b (<==> 1 - b/n < 0)
        n += 1.0;
        c *= (0.5 - b / n + 0.5) * x;
        w = c / (a + n);
        sum += w;
        if w.abs() <= tol {
            break;
        }
        if n >= 1e7 {
            // Series has not converged in 1e7 iterations.  This can indicate
            // that eps is too tight relative to a, or that the (a, b, x)
            // combination is pathological.
            eprintln!(
                "bpser(a={a}, b={b}, x={x}): series did not converge \
                 after 1e7 iterations; |w|/tol = {:.6}",
                w.abs() / tol
            );
            break;
        }
    }

    if log_p {
        if a * sum > -1.0 {
            ans += (a * sum).ln_1p();
        } else {
            ans = ML_NEGINF;
        }
    } else if a * sum > -1.0 {
        ans *= a.mul_add(sum, 1.0);
    } else {
        ans = 0.0;
    }
    return ans;
}

fn l_w_bpser(
    a0: f64,
    b0: f64,
    x0: f64,
    w: &mut f64,
    w1: &mut f64,
    eps: f64,
    do_swap: bool,
    log_p: bool,
) {
    *w = bpser(a0, b0, x0, eps, log_p);
    *w1 = if log_p {
        r_log1_exp(*w)
    } else {
        0.5 - *w + 0.5 
    };
    return l_end(w, w1, do_swap);
}

fn l_w1_bpser(
    a0: f64,
    b0: f64,
    y0: f64,
    w: &mut f64,
    w1: &mut f64,
    eps: f64,
    do_swap: bool,
    log_p: bool,
) {
    *w1 = bpser(b0, a0, y0, eps, log_p);
    *w = if log_p {
        r_log1_exp(*w1)
    } else {
        0.5 - *w1 + 0.5
    };
    return l_end(w, w1, do_swap);
}

fn l_bfrac(
    a0: f64,
    b0: f64,
    x0: f64,
    y0: f64,
    lambda: f64,
    eps: f64,
    w: &mut f64,
    w1: &mut f64,
    do_swap: bool,
    log_p: bool,
) {
    *w = bfrac(a0, b0, x0, y0, lambda, eps * 15.0, log_p);
    *w1 = if log_p {
        r_log1_exp(*w)
    } else {
        0.5 - *w + 0.5
    };
    return l_end(w, w1, do_swap);
}

// Evaluation of the appropriate algorithm.
fn l140(
    mut a0: f64,
    mut b0: f64,
    x0: f64,
    y0: f64,
    eps: f64,
    w: &mut f64,
    w1: &mut f64,
    do_swap: bool,
    ierr: &mut i32,
    mut ierr1: i32,
    log_p: bool,
) {
    /* b0 := fractional_part( b0 )  in (0, 1]  */
    let mut n: i32 = b0 as i32;
    b0 -= n as f64;
    if b0 == 0.0 {
        n -= 1;
        b0 = 1.0;
    }

    *w = bup(b0, a0, y0, x0, n, eps, false);
    // *w < MIN_POSITIVE means bup() produced a subnormal or underflowed result
    // that cannot be safely transformed to log scale.  Fall back to bpser
    // evaluated directly in log space, which avoids the underflow entirely.
    if *w < MIN_POSITIVE && log_p {
        b0 += n as f64;
        l_w_bpser(a0, b0, x0, w, w1, eps, do_swap, log_p);
        return;
    }

    if x0 <= 0.7 {
        *w += bpser(a0, b0, x0, eps, false);
        l_end_from_w(w, w1, do_swap, log_p);
        return;
    }

    if a0 <= 15.0 {
        n = 20;
        *w += bup(a0, b0, x0, y0, n, eps, false);
        a0 += n as f64;
    }

    bgrat(a0, b0, x0, y0, w, 15.0 * eps, &mut ierr1, false);
    if ierr1 != 0 {
        *ierr = 10 + ierr1;
    }
    l_end_from_w(w, w1, do_swap, log_p);
}

fn l131(
    a: f64,
    b: f64,
    x: f64,
    n: i32,
    a0: f64,
    b0: f64,
    x0: f64,
    y0: f64,
    w: &mut f64,
    w1: &mut f64,
    eps: f64,
    ierr: &mut i32,
    mut ierr1: i32,
    did_bup: bool,
    do_swap: bool,
    log_p: bool,
) {
    bgrat(b0, a0, y0, x0, w1, 15.0 * eps, &mut ierr1, false);
    if *w1 == 0.0 || (0.0 < *w1 && *w1 < MIN_POSITIVE) {
        // w1=0 or very close:
        // "almost surely" from underflow, try more: [2013-03-04]
        // FIXME: it is even better to do this in bgrat *directly* at least for the case
        //  !did_bup, i.e., where *w1 = (0 or -Inf) on entry
        if did_bup {
            *w1 = bup(b0 - n as f64, a0, y0, x0, n, eps, true);
        } else {
            *w1 = ML_NEGINF;
        }
        bgrat(b0, a0, y0, x0, w1, 15.0 * eps, &mut ierr1, true);
        if ierr1 != 0 {
            *ierr = 10 + ierr1;
        }
        l_end_from_w1_log(w, w1, do_swap, log_p);
        return;
    }
    if ierr1 != 0 {
        *ierr = 10 + ierr1;
    }
    if *w1 < 0.0 {
        eprintln!("bratio(a={}, b={}, x={}): bgrat() -> w1 = {}", a, b, x, *w1);
    }
    l_end_from_w1(w, w1, do_swap, log_p);
}

fn bratio_final_else(
    a: f64,
    b: f64,
    x: f64,
    y: f64,
    eps: f64,
    w: &mut f64,
    w1: &mut f64,
    ierr: &mut i32,
    ierr1: i32,
    log_p: bool,
) {
    /* L30: -------------------- both  a, b > 1  {a0 > 1  &  b0 > 1} ---*/
    /* lambda := a y - b x  =  (a + b)y  =  a - (a+b)x    {using x + y == 1},
        * ------ using the numerically best version : */
    let mut lambda: f64 = if (a + b).is_finite() {
        if a > b {
            y.mul_add(a + b, -b)
        } else {
            x.mul_add(-(a + b), a)
        }
    } else {
        y.mul_add(a, -b * x)
    };

    let do_swap: bool = lambda < 0.0;
    let a0: f64;
    let b0: f64;
    let x0: f64;
    let y0: f64;
    if do_swap {
        lambda = -lambda;
        a0 = b;
        x0 = y;
        b0 = a;
        y0 = x;
    } else {
        a0 = a;
        x0 = x;
        b0 = b;
        y0 = y;
    }

    if b0 < 40.0 {
        if b0 * x0 <= 0.7 || (log_p && lambda > 650.0) { // << added 2010-03; svn r51327
            l_w_bpser(a0, b0, x0, w, w1, eps, do_swap, log_p);
            return;
        } else {
            l140(a0, b0, x0, y0, eps, w, w1, do_swap, ierr, ierr1, log_p);
            return;
        }
    } else if a0 > b0 { /* ----  a0 > b0 >= 40  ---- */
        if b0 <= 100.0 || lambda > b0 * 0.03 {
            l_bfrac(a0, b0, x0, y0, lambda, eps, w, w1, do_swap, log_p);
            return;
        }
    } else if a0 <= 100.0 {
        l_bfrac(a0, b0, x0, y0, lambda, eps, w, w1, do_swap, log_p);
        return;
    } else if lambda > a0 * 0.03 {
        l_bfrac(a0, b0, x0, y0, lambda, eps, w, w1, do_swap, log_p);
        return;
    }

    /* else if none of the above    L180: */
    *w = basym(a0, b0, lambda, eps * 100.0, log_p);
    *w1 = if log_p {
        r_log1_exp(*w)
    } else {
        0.5 - *w + 0.5
    };
    return l_end(w, w1, do_swap);
}

pub fn bratio(a: f64, b: f64, x: f64, y: f64, w: &mut f64, w1: &mut f64, ierr: &mut i32, log_p: bool) {
    /* -----------------------------------------------------------------------
    *	      Evaluation of the Incomplete Beta function I_x(a,b)
    *		       --------------------
    *     It is assumed that a and b are nonnegative, and that x <= 1
    *     and y = 1 - x.  Bratio assigns w and w1 the values
    *			w  = I_x(a,b)
    *			w1 = 1 - I_x(a,b)
    *     ierr is a variable that reports the status of the results.
    *     If no input errors are detected then ierr is set to 0 and
    *     w and w1 are computed. otherwise, if an error is detected,
    *     then w and w1 are assigned the value 0 and ierr is set to
    *     one of the following values ...
    *	  ierr = 1  if a or b is negative
    *	  ierr = 2  if a = b = 0
    *	  ierr = 3  if x < 0 or x > 1
    *	  ierr = 4  if y < 0 or y > 1
    *	  ierr = 5  if x + y != 1
    *	  ierr = 6  if x = a = 0
    *	  ierr = 7  if y = b = 0
    *	  ierr = 8	(not used currently)
    *	  ierr = 9  NaN in a, b, x, or y
    *	  ierr = 10     (not used currently)
    *	  ierr = 11  bgrat() error code 1 [+ warning in bgrat()]
    *	  ierr = 12  bgrat() error code 2   (no warning here)
    *	  ierr = 13  bgrat() error code 3   (no warning here)
    *	  ierr = 14  bgrat() error code 4 [+ WARNING in bgrat()]
    * --------------------
    *     Written by Alfred H. Morris, Jr.
    *	  Naval Surface Warfare Center
    *	  Dahlgren, Virginia
    *     Revised ... Nov 1991
    * ----------------------------------------------------------------------- */

    let mut n: i32 = 0;
    let ierr1: i32 = 0;
    let z: f64;
    let a0: f64;
    let mut b0: f64;
    let x0: f64;
    let y0: f64;

    /*  eps is a machine dependent constant: the smallest
    *      floating point number for which   1. + eps > 1.
    * NOTE: for almost all purposes it is replaced by 1e-15 (~= 4.5 times larger)
    * below */
    let mut eps: f64 = 2.0 * d1mach(3); /* == DBL_EPSILON (in R, Rmath) */

    *w = r_d_0(log_p);
    *w1 = r_d_0(log_p);

    // safeguard, preventing infinite loops further down
    if x.is_nan() || y.is_nan() || a.is_nan() || b.is_nan() {
        *ierr = 9;
        return;
    }

    if a < 0.0 || b < 0.0 {
        *ierr = 1;
        return;
    }
    if a == 0.0 && b == 0.0 {
        *ierr = 2;
        return;
    }
    if x < 0.0 || x > 1.0 {
        *ierr = 3;
        return;
    }
    if y < 0.0 || y > 1.0 {
        *ierr = 4;
        return;
    }

    /* check that  'y == 1 - x' : */
    z = x + y - 1.0;
    if z.abs() > eps * 3.0 {
        *ierr = 5;
        return;
    }

    *ierr = 0;
    if x == 0.0 {
        if a == 0.0 {
            *ierr = 6;
            return;
        } else {
            *w = r_d_0(log_p);
            *w1 = r_d_1(log_p);
            return;
        }
    }

    if y == 0.0 {
        if b == 0.0 {
            *ierr = 7;
            return;
        } else {
            *w = r_d_1(log_p);
            *w1 = r_d_0(log_p);
            return;
        }
    }

    if a == 0.0 {
        *w = r_d_1(log_p);
        *w1 = r_d_0(log_p);
        return;
    }
    if b == 0.0 {
        *w = r_d_0(log_p);
        *w1 = r_d_1(log_p);
        return;
    }

    /* procedure for a and b < 0.001 * eps */
    // L230:  -- result *independent* of x (!)
    // *w  = a/(a+b)  and  w1 = b/(a+b) :
    eps = eps.max(1e-15);
    let a_lt_b: bool = a < b;
    if (if a_lt_b { b } else { a }) < eps * 0.001 {
        if log_p {
            if a_lt_b { // a < b
                *w = (-a / (a + b)).ln_1p();
                *w1 = (a / (a + b)).ln();
            } else { // b <= a
                *w = (b / (a + b)).ln();
                *w1 = (-b / (a + b)).ln_1p();
            }
        } else {
            *w = b / (a + b);
            *w1 = a / (a + b);
        }
        return;
    }

    /*------------------------ a <= 1  or  b <= 1 ---- */
    if a.min(b) <= 1.0 {
        let do_swap: bool = x > 0.5;
        if do_swap {
            a0 = b;
            x0 = y;
            b0 = a;
            y0 = x;
        } else {
            a0 = a;
            x0 = x;
            b0 = b;
            y0 = y;
        }
        /* now have  x0 <= 1/2 <= y0  (still  x0+y0 == 1) */

        if b0 < eps.min(eps * a0) {
            *w = fpser(a0, b0, x0, eps, log_p);
            *w1 = if log_p { r_log1_exp(*w) } else { 0.5 - *w + 0.5 };
            return l_end(w, w1, do_swap);
        }

        if a0 < eps.min(eps * b0) && b0 * x0 <= 1.0 {
            *w1 = apser(a0, b0, x0, eps);
            return l_end_from_w1(w, w1, do_swap, log_p);
        }

        let mut did_bup: bool = false;
        if a0.max(b0) > 1.0 { // L20:  min(a,b) <= 1 < max(a,b)
            if b0 <= 1.0 {
                l_w_bpser(a0, b0, x0, w, w1, eps, do_swap, log_p);
                return;
            }
            if x0 >= 0.29 { /* was 0.3, PR#13786 */
                l_w1_bpser(a0, b0, y0, w, w1, eps, do_swap, log_p);
                return;
            }
            if x0 < 0.1 && (x0 * b0).powf(a0) <= 0.7 {
                l_w_bpser(a0, b0, x0, w, w1, eps, do_swap, log_p);
                return;
            }
            if b0 > 15.0 {
                *w1 = 0.0;
                return l131(
                    a, b, x, n, a0, b0, x0, y0, w, w1, eps, ierr, ierr1, did_bup, do_swap, log_p,
                );
            }
        } else { /*  a, b <= 1 */
            if a0 >= b0.min(0.2) {
                return l_w_bpser(a0, b0, x0, w, w1, eps, do_swap, log_p);
            }
            if x0.powf(a0) <= 0.9 {
                return l_w_bpser(a0, b0, x0, w, w1, eps, do_swap, log_p);
            }
            if x0 >= 0.3 {
                return l_w1_bpser(a0, b0, y0, w, w1, eps, do_swap, log_p);
            }
        }
        n = 20; /* goto L130; */
        *w1 = bup(b0, a0, y0, x0, n, eps, false);
        did_bup = true;
        b0 += n as f64;
        return l131(
            a, b, x, n, a0, b0, x0, y0, w, w1, eps, ierr, ierr1, did_bup, do_swap, log_p,
        );

    /* else: a, b > 1 */
    } else {
        /* L30: -------------------- both  a, b > 1  {a0 > 1  &  b0 > 1} ---*/
        // Extracted this part into a separate function to reduce complexity.
        bratio_final_else(a, b, x, y, eps, w, w1, ierr, ierr1, log_p);
    }
}

fn fpser(a: f64, b: f64, x: f64, eps: f64, log_p: bool) -> f64 {
    /* ----------------------------------------------------------------------- *
    *                 EVALUATION OF I (A,B)
    *                                X
    *          FOR B < MIN(EPS, EPS*A) AND X <= 0.5
    * ----------------------------------------------------------------------- */

    let mut ans: f64;

    /* SET  ans := x^a : */
    if log_p {
        ans = a * x.ln();
    } else if a > eps * 0.001 {
        let t: f64 = a * x.ln();
        if t < exparg(1) { /* exp(t) would underflow */
            return 0.0;
        }
        ans = t.exp();
    } else {
        ans = 1.0;
    }

    /* NOTE THAT 1/B(A,B) = B */
    if log_p {
        ans += b.ln() - a.ln();
    } else {
        ans *= b / a;
    }

    let tol: f64 = eps / a;
    let mut an: f64 = a + 1.0;
    let mut t: f64 = x;
    let mut s: f64 = t / an;
    loop {
        an += 1.0;
        t *= x;
        let c: f64 = t / an;
        s += c;
        if c.abs() <= tol {
            break;
        }
    }

    if log_p {
        ans += (a * s).ln_1p();
    } else {
        ans *= a * s + 1.0;
    }
    ans
}

fn apser(a: f64, b: f64, x: f64, eps: f64) -> f64 {
    /* -----------------------------------------------------------------------
    *     apser() yields the incomplete beta ratio  I_{1-x}(b,a)  for
    *     a <= min(eps,eps*b), b*x <= 1, and x <= 0.5,  i.e., a is very small.
    *     Use only if above inequalities are satisfied.
    * ----------------------------------------------------------------------- */

    const G: f64 = 0.577215664901533;
    let bx: f64 = b * x;
    let mut t: f64 = x - bx;
    let c: f64 = if b * eps <= 0.02 {
        x.ln() + psi(b) + G + t
    } else { // b > 2e13 : psi(b) ~= log(b)
        (bx).ln() + G + t
    };
    let tol: f64 = eps * 5.0 * c.abs();
    let mut j: f64 = 1.0;
    let mut s: f64 = 0.0;
    loop {
        j += 1.0;
        t *= x - bx / j;
        let aj: f64 = t / j;
        s += aj;
        if aj.abs() <= tol {
            break;
        }
    }
    return -a * (c + s);
}

fn bup(a: f64, b: f64, x: f64, y: f64, n: i32, eps: f64, give_log: bool) -> f64 {
    /* ----------------------------------------------------------------------- */
    /*     EVALUATION OF I_x(A,B) - I_x(A+N,B) WHERE N IS A POSITIVE INT. */
    /*     EPS IS THE TOLERANCE USED. */
    /* ----------------------------------------------------------------------- */

    let mut ret_val: f64;
    let mut i: i32;
    let k: i32;
    let mut mu: i32;
    let mut d: f64;
    let mut l: f64;

    // Obtain the scaling factor exp(-mu) and exp(mu)*(x^a * y^b / beta(a,b))/a
    let apb: f64 = a + b;
    let ap1: f64 = a + 1.0;
    if n > 1 && a >= 1.0 && apb >= ap1 * 1.1 {
        mu = exparg(1).abs() as i32;
        k  = exparg(0) as i32;
        if mu > k {
            mu = k;
        }
        d = (-(mu as f64)).exp();
    } else {
        mu = 0;
        d = 1.0;
    }

    /* L10: */
    ret_val = if give_log {
        brcmp1(mu, a, b, x, y, true) - a.ln()
    } else {
        brcmp1(mu, a, b, x, y, false) / a
    };

    if n == 1 || (give_log && ret_val == ML_NEGINF) || (!give_log && ret_val == 0.0) {
        return ret_val;
    }

    let nm1: i32 = n - 1;
    let mut w: f64 = d;

    /*          LET K BE THE INDEX OF THE MAXIMUM TERM */
    let mut k: i32 = 0;
    if b > 1.0 {
        if y > 1e-4 {
            let r: f64 = (b - 1.0).mul_add(x / y, -a);
            if r >= 1.0 {
                k = if r < nm1 as f64 { r as i32 } else { nm1 };
            }
        } else {
            k = nm1;
        }

        //          ADD THE INCREASING TERMS OF THE SERIES - if k > 0
        /* L30: */
        for i in 0..k {
            l = i as f64;
            d *= (apb + l) / (ap1 + l) * x;
            w += d;
        }
    }

    // L40:     ADD THE REMAINING TERMS OF THE SERIES
    i = k;
    while i < nm1 {
        l = i as f64;
        d *= (apb + l) / (ap1 + l) * x;
        w += d;
        if d <= eps * w { /* relativ convergence (eps) */
            break;
        }
        i += 1;
    }

    // L50: TERMINATE THE PROCEDURE
    if give_log {
        ret_val += w.ln();
    } else {
        ret_val *= w;
    }
    ret_val
}

fn bfrac(a: f64, b: f64, x: f64, y: f64, lambda: f64, eps: f64, log_p: bool) -> f64 {
    /* -----------------------------------------------------------------------
        Continued fraction expansion for I_x(a,b) when a, b > 1.
        It is assumed that  lambda = (a + b)*y - b.
    -----------------------------------------------------------------------*/

    if !lambda.is_finite() {
        return NAN; // TODO: can return 0 or 1 (?)
    }
    let brc: f64 = brcomp(a, b, x, y, log_p);
    if brc.is_nan() { // e.g. from   L <- 1e308; pnbinom(L, L, mu = 5)
        return NAN;
    }
    if !log_p && brc == 0.0 {
        return 0.0;
    }

    let c: f64 = lambda + 1.0;
    let c0: f64 = b / a;
    let c1: f64 = 1.0 / a + 1.0;
    let yp1: f64 = y + 1.0;

    let mut n: f64 = 0.0;
    let mut p: f64 = 1.0;
    let mut s: f64 = a + 1.0;
    let mut an: f64 = 0.0;
    let mut bn: f64 = 1.0;
    let mut anp1: f64 = 1.0;
    let mut bnp1: f64 = c / c1;
    let mut r: f64 = c1 / c;
    let mut r0: f64;

    /*        CONTINUED FRACTION CALCULATION */
    loop {
        n += 1.0;
        let mut t: f64 = n / a;
        let w: f64 = n * (b - n) * x;
        let mut e: f64 = a / s;
        let alpha: f64 = p * (p + c0) * e * e * (w * x);
        e = (t + 1.0) / (c1 + t + t);
        let beta: f64 = w / s + e.mul_add(n.mul_add(yp1, c), n);
        p = t + 1.0;
        s += 2.0;

        /* update an, bn, anp1, and bnp1 */
        t = alpha * an + beta * anp1;
        an = anp1;
        anp1 = t;
        t = alpha * bn + beta * bnp1;
        bn = bnp1;
        bnp1 = t;
        r0 = r;
        r = anp1 / bnp1;

        if (r - r0).abs() <= eps * r {
            break;
        }

        /* rescale an, bn, anp1, and bnp1 */

        an /= bnp1;
        bn /= bnp1;
        anp1 = r;
        bnp1 = 1.0;

        if n >= 10000.0 {
            break;
        }
    }

    // arbitrary; had '1' --> infinite loop for  lambda = Inf
    if n >= 10000.0 && (r - r0).abs() > eps * r {
        eprintln!(
            "bfrac(a={}, b={}, x={}, y={}, lambda={}) did *not* converge (in 10000 steps)",
            a, b, x, y, lambda
        );
    }

    if log_p {
        brc + r.ln()
    } else {
        brc * r
    }
}

fn brcomp(a: f64, b: f64, x: f64, y: f64, log_p: bool) -> f64 {
    /* -----------------------------------------------------------------------
    *		 Evaluation of x^a * y^b / Beta(a,b)
    * ----------------------------------------------------------------------- */

    if x == 0.0 || y == 0.0 {
        return r_d_0(log_p);
    }

    // The (x, y) pair arrives as two separately rounded f64s: `betainc` forms `y = 1.0 - x`,
    // which is exact only for x >= 1/2. Both exponents below read a logarithm of one of
    // them, so half an ulp of 1 in `y` is worth `b·eps` in the exponent - 1.1e-14 at
    // b = 100, larger than anything else this function does, and larger than the error the
    // extra limb below removes.
    //
    // Whichever of the two is the smaller is the one still carrying information; the other
    // is recovered from it by `two_sum`, an error-free transformation, so the pair is
    // complementary to the last bit in both regimes. Same rule, and the same reason, as
    // `f::standardise` and the interior branch of `beta::pdf`.
    //
    // The two corrections are not separable. Today's rounded `y` and today's rounded
    // exponent partly cancel, so fixing the exponent alone *regresses* the mid-range -
    // 4.18e-15 to 4.99e-14 at a = b = 500, x = 0.45 (measured). Together they take that
    // point to 3.51e-16.
    let (x_dd, y_dd): ((f64, f64), (f64, f64)) = if x <= y {
        ((x, 0.0), two_sum(1.0, -x))
    } else {
        (two_sum(1.0, -y), (y, 0.0))
    };

    let a0: f64 = a.min(b);
    if a0 < 8.0 {
        let (lnx, lny) = if x <= 0.375 {
            (x.ln(), (-x).ln_1p())
        } else if y > 0.375 {
            (x.ln(), y.ln())
        } else {
            ((-y).ln_1p(), y.ln())
        };

        let mut z: f64 = b.mul_add(lny, a * lnx);
        if a0 >= 1.0 {
            z -= lbeta(a, b).unwrap();

            // Same trade as `bpser`'s prefactor: below |z| = 8 the single f64 is already
            // within ~4 ulp, and the pair is not worth its three `lgamma_dd`. Above it, the
            // logs are re-taken from `x_dd` / `y_dd`, which also retires the `x <= 0.375`
            // selection above - that branch exists to choose between `ln` and `ln_1p` on a
            // rounded complement, and there is no longer a rounded complement to choose on.
            if log_p || z.abs() <= 8.0 {
                return r_d_exp(log_p, z);
            }

            let (hi, lo): (f64, f64) = dd_sub(
                dd_add(dd_mul((a, 0.0), dd_ln(x_dd)), dd_mul((b, 0.0), dd_ln(y_dd))),
                lbeta_dd(a, b),
            );
            let e: f64 = hi.exp();

            return if e > MIN_POSITIVE && e.is_finite() {
                e.mul_add(lo, e) // e·(1 + lo) = exp(hi + lo)
            } else {
                (hi + lo).exp()
            };
        }

        /* -----------------------------------------------------------------------*/
        /*		PROCEDURE FOR a < 1 OR b < 1 */
        /* -----------------------------------------------------------------------*/

        let mut b0: f64 = a.max(b);
        if b0 >= 8.0 { /* L80: */
            let u: f64 = gamln1(a0) + algdiv(a0, b0);
            return if log_p {
                (a0).ln() + (z - u)
            } else {
                a0 * (z - u).exp()
            };
        }

        if b0 <= 1.0 { /*		algorithm for max(a,b) = b0 <= 1 */
            let e_z: f64 = r_d_exp(log_p, z);
            if !log_p && e_z == 0.0 { /* exp() underflow */
                return 0.0;
            }
            let apb: f64 = a + b;
            if apb > 1.0 {
                let u: f64 = a + b - 1.0;
                z = (gam1(u) + 1.0) / apb
            } else {
                z = gam1(apb) + 1.0;
            }
            let c: f64 = (gam1(a) + 1.0) * (gam1(b) + 1.0) / z;
            /* FIXME? log(a0*c)= log(a0)+ log(c) and that is improvable */
            return if log_p {
                e_z + (a0 * c).ln() - (a0 / b0).ln_1p()
            } else {
                e_z * (a0 * c) / (a0 / b0 + 1.0)
            };
        }

        /* else : 		  ALGORITHM FOR 1 < b0 < 8 */
        let mut u: f64 = gamln1(a0);
        let n: i32 = (b0 - 1.0) as i32;
        if n >= 1 {
            let mut c: f64 = 1.0;
            for _ in 1..=n {
                b0 -= 1.0;
                c *= b0 / (a0 + b0); 
            }
            u = c.ln() + u;
        }
        z -= u;
        b0 -= 1.0;
        let apb: f64 = a0 + b0;
        let t: f64;
        if apb > 1.0 {
            let u: f64 = a0 + b0 - 1.0;
            t = (gam1(u) + 1.0) / apb;
        } else {
            t = gam1(apb) + 1.0;
        }
        return if log_p {
            (a0).ln() + z + (gam1(b0)).ln_1p() - t.ln()
        } else {
            a0 * z.exp() * (gam1(b0) + 1.0) / t
        };
    } else {
        /* -----------------------------------------------------------------------*/
        /*		PROCEDURE FOR A >= 8 AND B >= 8 */
        /* -----------------------------------------------------------------------*/
        let s_dd: (f64, f64) = two_sum(a, b); // Exact a + b

        //   lambda = a - (a + b)x = (a + b)y - b
        // Two spellings of one quantity; the f64 code picks whichever subtraction does not
        // cancel, and that choice is kept here so the value stays the one `bfrac` is told it
        // has. In double-double neither spelling cancels: both operands are O(a), so the
        // difference is resolved to ~1e-32 of them however small lambda gets.
        let lambda_dd: (f64, f64) = if a <= b {
            dd_sub((a, 0.0), dd_mul(s_dd, x_dd))
        } else {
            dd_sub(dd_mul(s_dd, y_dd), (b, 0.0))
        };

        //   u = rlog1(-lambda/a) = -lambda/a - ln((a + b)x/a)
        //   v = rlog1( lambda/b) =  lambda/b - ln((a + b)y/b)
        //
        // One spelling now covers the whole range, so the `|e| > 0.6` split and the `rlog1`
        // rational approximation both go. The split existed because `1 + e` cancels as
        // e -> -1; here each log's argument is built from its own product - `(a + b)x/a` *is*
        // `1 + e`, formed without the subtraction - so the cancellation cannot arise. Near
        // the mode the *outer* subtraction cancels instead, down to e²/2, and 106 bits
        // resolve that unaided: the same argument `log_prefactor_dd` makes for `ln(1 + t) - t`.
        //
        // Building `u` and `v` as pairs is the point, not decorating the products. Held in
        // one f64, `u` is 12.34 at a = 30, b = 50, x = 6e-7, and `a·ulp(u)/2` is 2.7e-14 on
        // its own - `two_prod` on `a·u` would have bought nothing.
        let u_dd: (f64, f64) = dd_sub(
            dd_div(dd_neg(lambda_dd), (a, 0.0)),
            dd_ln(dd_div(dd_mul(s_dd, x_dd), (a, 0.0))),
        );
        let v_dd: (f64, f64) = dd_sub(
            dd_div(lambda_dd, (b, 0.0)),
            dd_ln(dd_div(dd_mul(s_dd, y_dd), (b, 0.0))),
        );

        let z_dd: (f64, f64) =
            dd_neg(dd_add(dd_mul((a, 0.0), u_dd), dd_mul((b, 0.0), v_dd)));

        // b·x0 = ab/(a + b) in both orientations - the `h`, `x0`, `y0` triple the old code
        // carried only ever fed this one product. Grouped so the quotient is taken first:
        // `b/(a + b) <= 1`, so `a·(b/(a + b))` cannot overflow the way `a·b` can, and it
        // costs two roundings where the old spelling cost four.
        let bx0: f64 = a * (b / (a + b));

        if log_p {
            (0.5_f64).mul_add(bx0.ln(), -M_LN_SQRT_2PI) + (z_dd.0 + z_dd.1) - bcorr(a, b)
        } else {
            // `bcorr` is O(1/(12·min(a,b))) <= 0.083, so its own f64 rounding is ~1e-17
            // absolute - under a tenth of an ulp of the density - and it stays a plain f64.
            let (hi, lo): (f64, f64) = dd_add(z_dd, (-bcorr(a, b), 0.0));
            let pref: f64 = ONE_OVER_SQRT_2PI * bx0.sqrt();
            let e: f64 = hi.exp();

            if e > MIN_POSITIVE && e.is_finite() {
                pref * e.mul_add(lo, e) // e·(1 + lo) = exp(hi + lo)
            } else {
                pref * (hi + lo).exp()
            }
        }
    }
}

fn brcmp1(mu: i32, a: f64, b: f64, x: f64, y: f64, give_log: bool) -> f64 {
    // -----------------------------------------------------------------------
    //          Evaluation of    exp(mu) * x^a * y^b / beta(a,b)
    // -----------------------------------------------------------------------

    /* Local variables */
    let mut c: f64;
    let t: f64;
    let mut u: f64;
    let mut z: f64;
    let a0: f64;
    let mut b0: f64;
    let apb: f64;

    // The (x, y) pair arrives as two separately rounded f64s - `betainc` forms `y = 1.0 - x`,
    // exact only for x >= 1/2 - and both branches below read a logarithm of one of them.
    // Half an ulp of 1 in `y` is worth `b·eps` in the exponent. Whichever of the two is the
    // smaller still carries information; the other is recovered from it by `two_sum`, an
    // error-free transformation. Same rule as `brcomp`, `f::standardise` and `beta::pdf`.
    let (x_dd, y_dd): ((f64, f64), (f64, f64)) = if x <= y {
        ((x, 0.0), two_sum(1.0, -x))
    } else {
        (two_sum(1.0, -y), (y, 0.0))
    };

    a0 = a.min(b);
    if a0 < 8.0 {
        let lnx: f64;
        let lny: f64;

        if x <= 0.375 {
            lnx = x.ln();
            lny = (-x).ln_1p();
        } else if y > 0.375 {
            // L11:
            lnx = x.ln();
            lny = y.ln();
        } else {
            lnx = (-y).ln_1p();
            lny = y.ln();
        }

        // L20:
        z = a * lnx + b * lny;
        if a0 >= 1.0 {
            z -= lbeta(a, b).unwrap();

            // Gate on the largest *term*, not on `z`. The three terms can cancel - `-ln B`
            // is positive and O(a·ln b) - so a small `z` does not imply a small error, and
            // it is the terms' roundings that `exp` will turn into relative error. This is
            // the same trade `bpser` and `brcomp` make, tightened: both of those gate on
            // `|z|`, which is safe for the shapes they see but is the looser test. Worth
            // back-applying to them as a follow-up.
            let mag: f64 = (a * lnx).abs().max((b * lny).abs());

            if give_log || mag <= 8.0 {
                return esum(mu, z, give_log);
            }

            // Re-taken from `x_dd` / `y_dd`, which also retires the `x <= 0.375` selection
            // above: that exists to choose between `ln` and `ln_1p` on a rounded complement,
            // and there is no longer a rounded complement to choose on.
            let z_dd: (f64, f64) = dd_sub(
                dd_add(dd_mul((a, 0.0), dd_ln(x_dd)), dd_mul((b, 0.0), dd_ln(y_dd))),
                lbeta_dd(a, b),
            );

            return esum_dd(mu, z_dd, give_log);
        }

        // else :
        // -------------------------------------------------------------------
        //              PROCEDURE FOR A < 1 OR B < 1
        // -------------------------------------------------------------------
        // L30:
        b0 = a.max(b);
        if b0 >= 8.0 {
            // L80:                  ALGORITHM FOR b0 >= 8
            u = gamln1(a0) + algdiv(a0, b0);
            return if give_log {
                (a0.ln()) + esum(mu, z - u, true)
            } else {
                a0 * esum(mu, z - u, false)
            };
        } else if b0 <= 1.0 {
            //                   a0 < 1, b0 <= 1
            let ans: f64 = esum(mu, z, give_log);
            if ans == (if give_log { ML_NEGINF } else { 0.0 }) {
                return ans;
            }

            apb = a + b;
            if apb > 1.0 {
                // L40:
                u = a + b - 1.0;
                z = (gam1(u) + 1.0) / apb;
            } else {
                z = gam1(apb) + 1.0;
            }

            // L50:
            c = if give_log {
                (1.0 + gam1(a)).ln() + (1.0 + gam1(b)).ln() - z.ln()
            } else {
                (gam1(a) + 1.0) * (gam1(b) + 1.0) / z
            };
            return if give_log {
                ans + a0.ln() + c - (1.0 + a0 / b0).ln()
            } else {
                ans * (a0 * c) / (a0 / b0 + 1.0)
            };
        }

        // else:               algorithm for    a0 < 1 < b0 < 8
        // L60:
        u = gamln1(a0);
        let n: i32 = (b0 - 1.0) as i32;
        if n >= 1 {
            c = 1.0;
            let mut i: i32 = 1;
            while i <= n {
                b0 -= 1.0;
                c *= b0 / (a0 + b0);
                // L61:
                i += 1;
            }
            u += c.ln(); // TODO?: log(c) = log( prod(...) ) =  sum( log(...) )
        }

        // L70:
        z -= u;
        b0 -= 1.0;
        apb = a0 + b0;
        if apb > 1.0 {
            // L71:
            t = (gam1(apb - 1.0) + 1.0) / apb;
        } else {
            t = gam1(apb) + 1.0;
        }
        return if give_log {
            a0.ln() + esum(mu, z, true) + (1.0 + gam1(b0)).ln() - t.ln()
        } else {
            a0 * esum(mu, z, false) * (gam1(b0) + 1.0) / t
        };
    } else {
        // -------------------------------------------------------------------
        //              PROCEDURE FOR A >= 8 AND B >= 8
        // -------------------------------------------------------------------
        let s_dd: (f64, f64) = two_sum(a, b); // Exact a + b

        //   lambda = a - (a + b)x = (a + b)y - b
        // Two spellings of one quantity; the f64 code picks whichever subtraction does not
        // cancel, and that choice is kept. In double-double neither cancels: both operands
        // are O(a), so the difference resolves to ~1e-32 of them however small lambda gets.
        let lambda_dd: (f64, f64) = if a > b {
            dd_sub(dd_mul(s_dd, y_dd), (b, 0.0))
        } else {
            dd_sub((a, 0.0), dd_mul(s_dd, x_dd))
        };

        //   u = rlog1(-lambda/a) = -lambda/a - ln((a + b)x/a)
        //   v = rlog1( lambda/b) =  lambda/b - ln((a + b)y/b)
        //
        // One spelling covers the whole range, so the `|e| > 0.6` split and the `rlog1`
        // rational approximation both go: each log's argument is built from its own product
        // - `(a + b)x/a` *is* `1 + e`, formed without the subtraction - so the cancellation
        // that forced the split cannot arise. Near the mode the outer subtraction cancels
        // instead, down to e²/2, which 106 bits resolve unaided.
        let u_dd: (f64, f64) = dd_sub(
            dd_div(dd_neg(lambda_dd), (a, 0.0)),
            dd_ln(dd_div(dd_mul(s_dd, x_dd), (a, 0.0))),
        );
        let v_dd: (f64, f64) = dd_sub(
            dd_div(lambda_dd, (b, 0.0)),
            dd_ln(dd_div(dd_mul(s_dd, y_dd), (b, 0.0))),
        );

        let z_dd: (f64, f64) =
            dd_neg(dd_add(dd_mul((a, 0.0), u_dd), dd_mul((b, 0.0), v_dd)));

        // x0 = a/(a + b) in both orientations, so b·x0 = ab/(a + b) and ln x0 = -ln1p(b/a).
        // The `h`, `x0`, `y0` triple only ever fed these two. `ln_1p` rather than
        // `(1.0 + b/a).ln()`: for b << a the latter rounds the 1 away.
        let lx0: f64 = -(b / a).ln_1p();
        let bx0: f64 = a * (b / (a + b));

        if give_log {
            ONE_OVER_SQRT_2PI.ln() + (b.ln() + lx0) / 2.0 - bcorr(a, b)
                + esum_dd(mu, z_dd, true)
        } else {
            // `bcorr` is O(1/(12·min(a,b))) <= 0.083, so its own rounding is ~1e-17
            // absolute - under a tenth of an ulp of the result - and it stays a plain f64.
            let z: f64 = esum_dd(mu, dd_add(z_dd, (-bcorr(a, b), 0.0)), false);
            ONE_OVER_SQRT_2PI * bx0.sqrt() * z
        }
    }
}

fn bgrat(a: f64, b: f64, x: f64, y: f64, w: &mut f64, eps: f64, ierr: &mut i32, log_w: bool) {
    /* -----------------------------------------------------------------------
    *     Asymptotic Expansion for I_x(a,b)  when a is larger than b.
    *     Compute   w := w + I_x(a,b)
    *     It is assumed a >= 15 and b <= 1.
    *     eps is the tolerance used.
    *     ierr is a variable that reports the status of the results.
    *
    * if(log_w),  *w  itself must be in log-space;
    *     compute   w := w + I_x(a,b)  but return *w = log(w):
    *          *w := log(exp(*w) + I_x(a,b)) = logspace_add(*w, log( I_x(a,b) ))
    * ----------------------------------------------------------------------- */

    let n_terms_bgrat: usize = 30;
    let mut c: Vec<f64> = vec![0.0f64; n_terms_bgrat];
    let mut d: Vec<f64> = vec![0.0f64; n_terms_bgrat];

    let bm1: f64 = b - 1.0;
    let nu: f64 = bm1.mul_add(0.5, a);    /* nu = a + (b-1)/2 =: T, in (9.1) of
                                    * Didonato & Morris(1992), p.362 */
    let lnx: f64 = if y > 0.375 { x.ln() } else { (-y).ln_1p() };
    let z: f64 = -nu * lnx; // z =: u in (9.1) of D.&M.(1992)

    if b * z == 0.0 { // should not happen, but does, e.g.,
    // for  pbeta(1e-320, 1e-5, 0.5)  i.e., _subnormal_ x,
    // Warning ... bgrat(a=20.5, b=1e-05, x=1, y=9.99989e-321): ..
        eprintln!(
            "bgrat(a={}, b={}, x={}, y={}): z={}, b*z == 0 underflow, hence inaccurate pbeta()",
            a, b, x, y, z
        );
        /* L_Error:    THE EXPANSION CANNOT BE COMPUTED */
        *ierr = 1;
        return;
    }

    /*                 COMPUTATION OF THE EXPANSION */
    /* r1 = b * (gam1(b) + 1.) * exp(b * log(z)),// = b/gamma(b+1) z^b = z^b /
       * gamma(b) set r := exp(-z) * z^b / gamma(b) ; gam1(b) = 1/gamma(b+1) - 1
       * , b in [-1/2, 3/2] */
    // exp(a*lnx) underflows for large (a * lnx); e.g. large a ==> using
    // log_r := log(r): r = r1 * exp(a * lnx) * exp(bm1 * 0.5 * lnx);
    // log(r)=log(b) + log1p(gam1(b)) + b * log(z) + (a * lnx) + (bm1 *
    // 0.5 * lnx),
    let log_r: f64 = b.ln() + gam1(b).ln_1p() + b.mul_add(z.ln(), nu * lnx);
    // FIXME work with  log_u = log(u)  also when log_p=false  (??)
    // u is 'factored out' from the expansion {and multiplied back, at
    // the end}:
    let log_u: f64 = log_r - (algdiv(b, a) + b * nu.ln());
    // algdiv(b,a) = log(gamma(a)/gamma(a+b))
    /* u = (log_p) ? log_r - u : exp(log_r-u); // =: M  in (9.2) of {reference
        above} */
    /* u = algdiv(b, a) + b * log(nu);// algdiv(b,a) =
        log(gamma(a)/gamma(a+b)) */
    // u = (log_p) ? log_u : exp(log_u); // =: M  in (9.2) of {reference
    // above}
    let u: f64 = log_u.exp();

    if log_u == ML_NEGINF {
        /* L_Error:    THE EXPANSION CANNOT BE COMPUTED */
        *ierr = 2;
        return;
    }

    let u_0: bool = u == 0.0; // underflow --> do work with log(u) == log_u !
    let l: f64 = if log_w { // := *w/u .. but with care: such that it also works when u
                            // underflows to 0:
        if *w == ML_NEGINF {
            0.0
        } else {
            (*w - log_u).exp()
        }
    } else if *w == 0.0 {
        0.0
    } else {
        ((*w).ln() - log_u).exp()
    };

    let q_r: f64 = grat_r(b, z, log_r, eps); // = q/r of former grat1(b,z, r, &p, &q)
    let v: f64 = 0.25 / (nu * nu);
    let t2: f64 = lnx * 0.25 * lnx;
    let mut j: f64 = q_r;
    let mut sum: f64 = j;
    let mut t: f64 = 1.0;
    let mut cn: f64 = 1.0;
    let mut n2: f64 = 0.0;

    for n in 1..=n_terms_bgrat {
        let bp2n: f64 = b + n2;
        j = (bp2n * (bp2n + 1.0) * j + (z + bp2n + 1.0) * t) * v;
        n2 += 2.0;
        t *= t2;
        cn /= n2 * (n2 + 1.0);
        let nm1: usize = n - 1;
        c[nm1] = cn;
        let mut s: f64 = 0.0;
        if n > 1 {
            let mut coef: f64 = b - n as f64;
            for i in 1..=nm1 {
                s += coef * c[i - 1] * d[nm1 - i];
                coef += b;
            }
        }
        d[nm1] = bm1 * cn + s / (n as f64);
        let dj: f64 = d[nm1] * j;
        sum += dj;
        if sum <= 0.0 {
            /* L_Error:    THE EXPANSION CANNOT BE COMPUTED */
            *ierr = 3;
            return;
        }
        if dj.abs() <= eps * (sum + l) {
            *ierr = 0;
            break;
        } else if n == n_terms_bgrat { // never? ; please notify R-core if seen:
            *ierr = 4;
            eprintln!(
                "bgrat(a={}, b={}, x={}) *no* convergence: dj={}, rel.err={}",
                a,
                b,
                x,
                dj,
                dj.abs() / (sum + l)
            );
        }
    }

    /*                    ADD THE RESULTS TO W */
    if log_w {
        *w = logspace_add(*w, log_u + sum.ln());
    } else {
        *w += if u_0 { (log_u + sum.ln()).exp() } else { u * sum };
    }
}

fn grat_r(a: f64, x: f64, log_r: f64, eps: f64) -> f64 {
    /* -----------------------------------------------------------------------
    *        Scaled complement of incomplete gamma ratio function
    *                   grat_r(a,x,r) :=  Q(a,x) / r
    * where
    *               Q(a,x) = pgamma(x,a, lower.tail=false)
    *     and            r = e^(-x)* x^a / Gamma(a) ==  exp(log_r)
    *
    *     It is assumed that a <= 1.  eps is the tolerance to be used.
    * ----------------------------------------------------------------------- */

    if a * x == 0.0 { /* L130: */
        if x <= a {
            /* L100: */ return (-log_r).exp();
        } else {
            /* L110:*/ return 0.0;
        }
    } else if a == 0.5 { // e.g. when called from pt()
        /* L120: */
        if x < 0.25 {
            let p: f64 = erf(x.sqrt()).unwrap();
            return (0.5 - p + 0.5) * (-log_r).exp();
        } else { // 2013-02-27: improvement for "large" x: direct computation of
             // q/r:
            let sx: f64 = x.sqrt();
            let q_r: f64 = erfc1(1, sx) / sx * M_SQRT_PI;
            return q_r;
        }
    } else if x < 1.1 { /* L10:  Taylor series for  P(a,x)/x^a */
        let mut an: f64 = 3.0;
        let mut c: f64 = x;
        let mut sum: f64 = x / (a + 3.0);
        let tol: f64 = eps * 0.1 / (a + 1.0);
        loop {
            an += 1.0;
            c *= -(x / an);
            let t: f64 = c / (a + an);
            sum += t;
            if t.abs() <= tol {
                break;
            }
        }
        let j: f64 = a * x * ((sum / 6.0 - 0.5 / (a + 2.0)) * x + 1.0 / (a + 1.0));
        let z: f64 = a * x.ln();
        let h: f64 = gam1(a);
        let g: f64 = h + 1.0;

        if (x >= 0.25 && (a < x / 2.59)) || (z > -0.13394) {
            // L40:
            let l: f64 = z.exp_m1();
            let q: f64 = ((l + 0.5 + 0.5) * j - l) * g - h;
            if q <= 0.0 {
                /* L110:*/ return 0.0;
            } else {
                return q * (-log_r).exp();
            }
        } else {
            let p: f64 = z.exp() * g * (0.5 - j + 0.5);
            return /* q/r = */ (0.5 - p + 0.5) * (-log_r).exp();
        }
    } else {
        /* L50: ----  (x >= 1.1)  ---- Continued Fraction Expansion */
        let mut a2n_1: f64 = 1.0;
        let mut a2n: f64 = 1.0;
        let mut b2n_1: f64 = x;
        let mut b2n: f64 = x + (1.0 - a);
        let mut c: f64 = 1.0;
        let mut am0: f64;
        let mut an0: f64;
        loop {
            a2n_1 = x * a2n + c * a2n_1;
            b2n_1 = x * b2n + c * b2n_1;
            am0 = a2n_1 / b2n_1;
            c += 1.0;
            let c_a: f64 = c - a;
            a2n = a2n_1 + c_a * a2n;
            b2n = b2n_1 + c_a * b2n;
            an0 = a2n / b2n;
            if (an0 - am0).abs() < eps * an0 {
                break;
            }
        }
        an0
    }
}

fn basym(a: f64, b: f64, lambda: f64, eps: f64, log_p: bool) -> f64 {
    /* ----------------------------------------------------------------------- */
    /*     ASYMPTOTIC EXPANSION FOR I_x(A,B) FOR LARGE A AND B. */
    /*     LAMBDA = (A + B)*Y - B  AND EPS IS THE TOLERANCE USED. */
    /*     IT IS ASSUMED THAT LAMBDA IS NONNEGATIVE AND THAT */
    /*     A AND B ARE GREATER THAN OR EQUAL TO 15. */
    /* ----------------------------------------------------------------------- */

    /* ------------------------ */
    /*     ****** NUM IS THE MAXIMUM VALUE THAT N CAN TAKE IN THE DO LOOP */
    /*            ENDING AT STATEMENT 50. IT IS REQUIRED THAT NUM BE EVEN. */
    let num_it: usize = 20;

    /*            THE ARRAYS A0, B0, C, D HAVE DIMENSION NUM + 1. */
    const E0: f64 = TWO_OVER_SQRT_PI;           /* e0 == 2/sqrt(pi) */
    const E1: f64 = TWO_POWER_MINUS_3_OVER_TWO; /* e1 == 2^(-3/2)   */
    const LN_E0: f64 = LN_TWO_OVER_SQRT_PI;     /* == ln(e0) */

    let mut a0: Vec<f64> = vec![0.0f64; num_it + 1];
    let mut b0: Vec<f64> = vec![0.0f64; num_it + 1];
    let mut c: Vec<f64> = vec![0.0f64; num_it + 1];
    let mut d: Vec<f64> = vec![0.0f64; num_it + 1];

    let f: f64 = a * rlog1(-lambda / a) + b * rlog1(lambda / b);
    let t: f64 = if log_p { -f } else { (-f).exp() };
    if !log_p && t == 0.0 {
        return 0.0; /* once underflow, always underflow .. */
    }

    let z0: f64 = f.sqrt();
    let z: f64 = z0 / E1 * 0.5;
    let z2: f64 = f + f;
    let h: f64;
    let r0: f64;
    let r1: f64;
    let w0: f64;

    if a < b {
        h = a / b;
        r0 = 1.0 / (h + 1.0);
        r1 = (b - a) / b;
        w0 = 1.0 / (a * (h + 1.0)).sqrt();
    } else {
        h = b / a;
        r0 = 1.0 / (h + 1.0);
        r1 = (b - a) / a;
        w0 = 1.0 / (b * (h + 1.0)).sqrt();
    }

    a0[0] = r1 * 0.66666666666666663;
    c[0] = -0.5 * a0[0];
    d[0] = -c[0];
    let mut j0: f64 = 0.5 / E0 * erfc1(1, z0);
    let mut j1: f64 = E1;
    let mut sum: f64 = j0 + d[0] * w0 * j1;

    let mut s: f64 = 1.0;
    let h2: f64 = h * h;
    let mut hn: f64 = 1.0;
    let mut w: f64 = w0;
    let mut znm1: f64 = z;
    let mut zn: f64 = z2;

    for n in (2..=num_it).step_by(2) {
        hn *= h2;
        a0[n - 1] = r0 * 2.0 * (h * hn + 1.0) / (n as f64 + 2.0);
        let np1: usize = n + 1;
        s += hn;
        a0[np1 - 1] = r1 * 2.0 * s / (n as f64 + 3.0);

        for i in n..=np1 {
            let r: f64 = (i as f64 + 1.0) * -0.5;
            b0[0] = r * a0[0];
            for m in 2..=i {
                let mut bsum: f64 = 0.0;
                for j in 1..=m - 1 {
                    let mmj: usize = m - j;
                    bsum += (j as f64 * r - mmj as f64) * a0[j - 1] * b0[mmj - 1];
                }
                b0[m - 1] = r * a0[m - 1] + bsum / (m as f64);
            }
            c[i - 1] = b0[i - 1] / (i as f64 + 1.0);

            let mut dsum: f64 = 0.0;
            for j in 1..=i - 1 {
                dsum += d[i - j - 1] * c[j - 1];
            }
            d[i - 1] = -(dsum + c[i - 1]);
        }

        j0 = E1 * znm1 + (n as f64 - 1.0) * j0;
        j1 = E1 * zn + n as f64 * j1;
        znm1 *= z2;
        zn *= z2;
        w *= w0;
        let t0: f64 = d[n - 1] * w * j0;
        w *= w0;
        let t1: f64 = d[np1 - 1] * w * j1;
        sum += t0 + t1;
        if t0.abs() + t1.abs() <= eps * sum {
            break;
        }
    }

    if log_p {
        LN_E0 + t - bcorr(a, b) + sum.ln()
    } else {
        let u: f64 = (-bcorr(a, b)).exp();
        E0 * t * u * sum
    }
}

fn exparg(l: i32) -> f64 {
    /* --------------------------------------------------------------------
    *     If l = 0 then  exparg(l) = The largest positive W for which
    *     exp(W) can be computed. With 0.99999 fuzz  ==> exparg(0) =   709.7756
    nowadays

    *     if l = 1 (nonzero) then  exparg(l) = the largest negative W for
    *     which the computed value of exp(W) is nonzero.
    *     With 0.99999 fuzz			  ==> exparg(1) =  -709.0825
    nowadays

    *     Note... only an approximate value for exparg(L) is needed.
    * -------------------------------------------------------------------- */

    let lnb: f64 = 0.69314718055995;
    let m: i32 = if l == 0 {
        i1mach(16) as i32
    } else {
        i1mach(15) as i32 - 1
    };
    m as f64 * lnb * 0.99999
}

/// `exp(mu + hi)·(1 + lo)` - `esum` with the exponent's second limb carried in.
///
/// The `hi` path is `esum` unchanged, so all of its overflow branching is reused; the
/// residual is applied afterwards as a single fused multiply-add, and only where the result
/// is a normal number. Where it is not, `lo` is worth less than an ulp of a subnormal and
/// folding it back into the exponent is the only thing that keeps the leading digits.
///
/// The `give_log` path collapses the pair: the caller wants a logarithm, and one f64 is all
/// it can hold.
fn esum_dd(mu: i32, z: (f64, f64), give_log: bool) -> f64 {
    if give_log {
        return z.0 + z.1 + mu as f64;
    }

    let e: f64 = esum(mu, z.0, false);

    if e > MIN_POSITIVE && e.is_finite() {
        e.mul_add(z.1, e) // e·(1 + lo)
    } else {
        esum(mu, z.0 + z.1, false)
    }
}

fn esum(mu: i32, x: f64, give_log: bool) -> f64 {
    /* ----------------------------------------------------------------------- */
    /*                    EVALUATION OF EXP(MU + X) */
    /* ----------------------------------------------------------------------- */

    if give_log {
        x + mu as f64

    // else :
    } else {
        let w: f64;
        if x > 0.0 { /* L10: */
            if mu > 0 {
                return (mu as f64).exp() * x.exp();
            }
            w = mu as f64 + x;
            if w < 0.0 {
                return (mu as f64).exp() * x.exp();
            }
        } else { /* x <= 0 */
            if mu < 0 {
                return (mu as f64).exp() * x.exp();
            }
            w = mu as f64 + x;
            if w > 0.0 {
                return (mu as f64).exp() * x.exp();
            }
        }
        w.exp()
    }
}

fn rlog1(x: f64) -> f64 {
    /* -----------------------------------------------------------------------
    *             Evaluation of the function  x - ln(1 + x)
    * ----------------------------------------------------------------------- */
    const A: f64 = 0.0566749439387324;
    const B: f64 = 0.0456512608815524;
    const P0: f64 = 0.333333333333333;
    const P1: f64 = -0.224696413112536;
    const P2: f64 = 0.00620886815375787;
    const Q1: f64 = -1.27408923933623;
    const Q2: f64 = 0.354508718369557;

    let mut h: f64;
    let r: f64;
    let t: f64;
    let w: f64;
    let w1: f64;

    if x < -0.39 || x > 0.57 { /* direct evaluation */
        w = x + 0.5 + 0.5;
        x - w.ln()
    } else {
        if x < -0.18 { /* L10: */
            h = x + 0.3;
            h /= 0.7;
            w1 = A - h * 0.3;
        } else if x > 0.18 { /* L20: */
            h = x * 0.75 - 0.25;
            w1 = B + h / 3.0;
        } else { /*		Argument Reduction */
            h = x;
            w1 = 0.;
        }

        /* L30:              	Series Expansion */
        r = h / (h + 2.0);
        t = r * r;
        w = ((P2 * t + P1) * t + P0) / ((Q2 * t + Q1) * t + 1.0);
        t * 2.0 * (1.0 / (1.0 - r) - r * w) + w1
    }
}

fn erfc1(ind: i32, x: f64) -> f64 {
    /* ----------------------------------------------------------------------- */
    /*         EVALUATION OF THE COMPLEMENTARY ERROR FUNCTION */
 
    /*          ERFC1(IND,X) = ERFC(X)            IF IND = 0 */
    /*          ERFC1(IND,X) = EXP(X*X)*ERFC(X)   OTHERWISE */
    /* ----------------------------------------------------------------------- */
 
    if ind == 0 {
        return erfc(x).unwrap();
    }
 
    // Scaled complementary error function  erfcx(x) = exp(x^2) * erfc(x).
    //
    // The naive `(x*x).exp() * erfc(x)` breaks for large x: exp(x^2) overflows
    // to +inf (x^2 > 709.78, i.e. x > ~26.6) while erfc(x) underflows to 0,
    // giving inf * 0 = NaN.  This routine is called from grat_r() and basym()
    // exactly in that large-argument regime (e.g. bgrat with a = df/2 large),
    // so the scaled value must be formed *directly*, never via exp(x^2).
    //
    // For x < 0 use the reflection erfcx(x) = 2*exp(x^2) - erfcx(-x); this may
    // overflow to +inf for very negative x, which is the correct value.
    if x < 0.0 {
        return 2.0 * (x * x).exp() - erfc1(ind, -x);
    }
 
    // 0 <= x <= 26 : exp(x^2) is finite (<= exp(676) ~ 1e293) and erfc(x) has
    // not underflowed, so the direct product is accurate and cannot overflow.
    if x <= 26.0 {
        return (x * x).exp() * erfc(x).unwrap();
    }
 
    // x > 26 : evaluate the scaled tail directly using Cody's region-3 rational
    // approximation (|x| > 4).  This is `erfc`'s region-3 expression with the
    // exp(-x^2) factor omitted, so no overflow/underflow ever occurs:
    //     erfcx(x) = (1/x) * ( (1/x^2) * xnum/xden + 1/sqrt(pi) ).
    // Region-3 coefficients (identical to those in special::erfc).
    const P: [f64; 6] = [
        -6.587_491_615_298_378_031_57e-4,
        -1.608_378_514_874_227_662_78e-2,
        -1.257_817_261_112_292_462_04e-1,
        -3.603_448_999_498_044_394_29e-1,
        -3.053_266_349_612_323_440_35e-1,
        -1.631_538_713_730_209_784_98e-2,
    ];
    const Q: [f64; 6] = [
        2.335_204_976_268_691_854_43e-3,
        6.051_834_131_244_131_911_78e-2,
        5.279_051_029_514_284_122_48e-1,
        1.872_952_849_923_460_472_09e00,
        2.568_520_192_289_822_420_72e00,
        1.000_000_000_000_000_000_00e00,
    ];
 
    let t: f64 = 1.0 / (x * x);
 
    // Compensated Horner Scheme
    let mut chs_s: f64 = P[5];
    let mut chs_c: f64 = 0.0;
    for &coeff in &[P[4], P[3], P[2], P[1], P[0]] {
        let (p, p_err) = two_prod(chs_s, t);
        let (s, s_err) = two_sum(p, coeff);
        chs_s = s;
        let (c_prod, c_prod_err) = two_prod(chs_c, t);
        let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
        chs_c = c_sum + (c_prod_err + c_sum_err);
    }
    let xnum: f64 = chs_s + chs_c;
 
    // Compensated Horner Scheme
    let mut chs_s: f64 = Q[5];
    let mut chs_c: f64 = 0.0;
    for &coeff in &[Q[4], Q[3], Q[2], Q[1], Q[0]] {
        let (p, p_err) = two_prod(chs_s, t);
        let (s, s_err) = two_sum(p, coeff);
        chs_s = s;
        let (c_prod, c_prod_err) = two_prod(chs_c, t);
        let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
        chs_c = c_sum + (c_prod_err + c_sum_err);
    }
    let xden: f64 = chs_s + chs_c;
 
    (1.0 / x) * t.mul_add(xnum / xden, ONE_OVER_SQRT_PI)
}

fn gam1(a: f64) -> f64 {
    /*     ------------------------------------------------------------------ */
    /*     COMPUTATION OF 1/GAMMA(A+1) - 1  FOR -0.5 <= A <= 1.5 */
    /*     ------------------------------------------------------------------ */

    let mut t: f64 = a;
    let d: f64 = a - 0.5;
    // t := if(a > 1/2)  a-1  else  a
    if d > 0.0 {
        t = d - 0.5;
    }
    if t < 0.0 { /* L30: */
        const R: [f64; 9] = [
            -0.422784335098468,
            -0.771330383816272,
            -0.244757765222226,
            0.118378989872749,
            9.30357293360349e-4,
            -0.0118290993445146,
            0.00223047661158249,
            2.66505979058923e-4,
            -1.32674909766242e-4,
        ];
        const S1: f64 = 0.273076135303957;
        const S2: f64 = 0.0559398236957378;

        // Compensated Horner Scheme
        let mut chs_s: f64 = R[8];
        let mut chs_c: f64 = 0.0;
        for &coeff in &[R[7], R[6], R[5], R[4], R[3], R[2], R[1], R[0]] {
            let (p, p_err) = two_prod(chs_s, t);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, t);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let top: f64 = chs_s + chs_c;

        let bot: f64 = t.mul_add(t.mul_add(S2, S1), 1.0);
        let w: f64 = top / bot;
        if d > 0.0 {
            t * w / a
        } else {
            a * (w + 0.5 + 0.5)
        }
    } else if t == 0.0 { // L10: a in {0, 1}
        0.0
    } else { /* t > 0;  L20: */
        const P: [f64; 7] = [
            0.577215664901533,
            -0.409078193005776,
            -0.230975380857675,
            0.0597275330452234,
            0.0076696818164949,
            -0.00514889771323592,
            5.89597428611429e-4,
        ];
        const Q: [f64; 5] = [
            1.0,
            0.427569613095214,
            0.158451672430138,
            0.0261132021441447,
            0.00423244297896961,
        ];

        // Horner's method (Naive Horner's method is required or it fails a test)
        let mut top: f64 = P[6] * t;
        top = (top + P[5]) * t;
        top = (top + P[4]) * t;
        top = (top + P[3]) * t;
        top = (top + P[2]) * t;
        top = (top + P[1]) * t;
        top += P[0];

        // Compensated Horner Scheme
        let mut chs_s: f64 = Q[4];
        let mut chs_c: f64 = 0.0;
        for &coeff in &[Q[3], Q[2], Q[1], Q[0]] {
            let (p, p_err) = two_prod(chs_s, t);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, t);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let bot: f64 = chs_s + chs_c;

        let w: f64 = top / bot;
        if d > 0.0 {
            t / a * (w - 0.5 - 0.5)
        } else {
            a * w
        }
    }
}

fn gamln1(a: f64) -> f64 {
    /* ----------------------------------------------------------------------- */
    /*     EVALUATION OF LN(GAMMA(1 + A)) FOR -0.2 <= A <= 1.25 */
    /* ----------------------------------------------------------------------- */

    if a < 0.6 {
        const P0: f64 = 0.577215664901533;
        const P1: f64 = 0.844203922187225;
        const P2: f64 = -0.168860593646662;
        const P3: f64 = -0.780427615533591;
        const P4: f64 = -0.402055799310489;
        const P5: f64 = -0.0673562214325671;
        const P6: f64 = -0.00271935708322958;
        const Q1: f64 = 2.88743195473681;
        const Q2: f64 = 3.12755088914843;
        const Q3: f64 = 1.56875193295039;
        const Q4: f64 = 0.361951990101499;
        const Q5: f64 = 0.0325038868253937;
        const Q6: f64 = 6.67465618796164e-4;

        // Compensated Horner Scheme
        let mut chs_s: f64 = P6;
        let mut chs_c: f64 = 0.0;
        for &coeff in &[P5, P4, P3, P2, P1, P0] {
            let (p, p_err) = two_prod(chs_s, a);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, a);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let w_top: f64 = chs_s + chs_c;

        // Compensated Horner Scheme
        let mut chs_s: f64 = Q6;
        let mut chs_c: f64 = 0.0;
        for &coeff in &[Q5, Q4, Q3, Q2, Q1, 1.0] {
            let (p, p_err) = two_prod(chs_s, a);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, a);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let w_bot: f64 = chs_s + chs_c;

        let w: f64 = w_top / w_bot;
        -a * w
    } else { /* 0.6 <= a <= 1.25 */
        const R0: f64 = 0.422784335098467;
        const R1: f64 = 0.848044614534529;
        const R2: f64 = 0.565221050691933;
        const R3: f64 = 0.156513060486551;
        const R4: f64 = 0.017050248402265;
        const R5: f64 = 4.97958207639485e-4;
        const S1: f64 = 1.24313399877507;
        const S2: f64 = 0.548042109832463;
        const S3: f64 = 0.10155218743983;
        const S4: f64 = 0.00713309612391;
        const S5: f64 = 1.16165475989616e-4;

        let x: f64 = a - 1.0;

        // Compensated Horner Scheme
        let mut chs_s: f64 = R5;
        let mut chs_c: f64 = 0.0;
        for &coeff in &[R4, R3, R2, R1, R0] {
            let (p, p_err) = two_prod(chs_s, x);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, x);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let w_top: f64 = chs_s + chs_c;

        // Compensated Horner Scheme
        let mut chs_s: f64 = S5;
        let mut chs_c: f64 = 0.0;
        for &coeff in &[S4, S3, S2, S1, 1.0] {
            let (p, p_err) = two_prod(chs_s, x);
            let (s, s_err) = two_sum(p, coeff);
            chs_s = s;
            let (c_prod, c_prod_err) = two_prod(chs_c, x);
            let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
            chs_c = c_sum + (c_prod_err + c_sum_err);
        }
        let w_bot: f64 = chs_s + chs_c;

        let w: f64 = w_top / w_bot;
        x * w
    }
}

fn psi(x: f64) -> f64 {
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
    let d2: f64;
    let mut w: f64;
    let z: f64;
    let mut den: f64;
    let mut aug: f64;
    let mut sgn: f64;
    let xmx0: f64;
    let mut xmax1: f64;
    let mut upper: f64;
    let xsmall: f64;

    /* --------------------------------------------------------------------- */
    /*     MACHINE DEPENDENT CONSTANTS ... */
    /* --------------------------------------------------------------------- */
    /*	  XMAX1	 = THE SMALLEST POSITIVE FLOATING POINT CONSTANT
                        WITH ENTIRELY INT REPRESENTATION.  ALSO USED
                        AS NEGATIVE OF LOWER BOUND ON ACCEPTABLE NEGATIVE
                        ARGUMENTS AND AS THE POSITIVE ARGUMENT BEYOND WHICH
                        PSI MAY BE REPRESENTED AS LOG(X).
    * Originally:  xmax1 = amin1(ipmpar(3), 1./spmpar(1))  */
    xmax1 = i32::MAX as f64;
    d2 = 0.5 / d1mach(3); /*= 0.5 / (0.5 * DBL_EPS) = 1/DBL_EPSILON = 2^52 */
    if xmax1 > d2 {
        xmax1 = d2;
    }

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

fn bcorr(a0: f64, b0: f64) -> f64 {
    /* ----------------------------------------------------------------------- */
    /*     EVALUATION OF  DEL(A0) + DEL(B0) - DEL(A0 + B0)  WHERE */
    /*     LN(GAMMA(A)) = (A - 0.5)*LN(A) - A + 0.5*LN(2*PI) + DEL(A). */
    /*     IT IS ASSUMED THAT A0 >= 8 AND B0 >= 8. */

    /* ----------------------------------------------------------------------- */
    /* Initialized data */
    const C0: f64 = 0.0833333333333333;
    const C1: f64 = -0.00277777777760991;
    const C2: f64 = 7.9365066682539e-4;
    const C3: f64 = -5.9520293135187e-4;
    const C4: f64 = 8.37308034031215e-4;
    const C5: f64 = -0.00165322962780713;

    /* System generated locals */
    let ret_val: f64;
    let mut r1: f64;

    /* Local variables */
    let a: f64;
    let b: f64;
    let c: f64;
    let h: f64;
    let mut t: f64;
    let mut w: f64;
    let x: f64;
    let s3: f64;
    let s5: f64;
    let x2: f64;
    let s7: f64;
    let s9: f64;
    let s11: f64;
    /* ------------------------ */
    a = a0.min(b0);
    b = a0.max(b0);

    h = a / b;
    c = h / (h + 1.0);
    x = 1.0 / (h + 1.0);
    x2 = x * x;

    /*                SET SN = (1 - X^N)/(1 - X) */
    s3 = x + x2 + 1.0;
    s5 = x2.mul_add(s3, x + 1.0);
    s7 = x2.mul_add(s5, x + 1.0);
    s9 = x2.mul_add(s7, x + 1.0);
    s11 = x2.mul_add(s9, x + 1.0);

    /*                SET W = DEL(B) - DEL(A + B) */

    /* Computing 2nd power */
    r1 = 1.0 / b;
    t = r1 * r1;

    // Compensated Horner Scheme
    let mut chs_s: f64 = C5 * s11;
    let mut chs_c: f64 = 0.0;
    for &coeff in &[C4 * s9, C3 * s7, C2 * s5, C1 * s3, C0] {
        let (p, p_err) = two_prod(chs_s, t);
        let (s, s_err) = two_sum(p, coeff);
        chs_s = s;
        let (c_prod, c_prod_err) = two_prod(chs_c, t);
        let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
        chs_c = c_sum + (c_prod_err + c_sum_err);
    }
    w = chs_s + chs_c;
    w *= c / b;

    /*                   COMPUTE  DEL(A) + W */

    /* Computing 2nd power */
    r1 = 1.0 / a;
    t = r1 * r1;

    // Compensated Horner Scheme
    let mut chs_s: f64 = C5;
    let mut chs_c: f64 = 0.0;
    for &coeff in &[C4, C3, C2, C1, C0] {
        let (p, p_err) = two_prod(chs_s, t);
        let (s, s_err) = two_sum(p, coeff);
        chs_s = s;
        let (c_prod, c_prod_err) = two_prod(chs_c, t);
        let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
        chs_c = c_sum + (c_prod_err + c_sum_err);
    }
    ret_val = (chs_s + chs_c).mul_add(1.0 / a, w);
    return ret_val;
}

fn algdiv(a: f64, b: f64) -> f64 {
    /* ----------------------------------------------------------------------- */
    /*     COMPUTATION OF LN(GAMMA(B)/GAMMA(A+B)) WHEN B >= 8 */
    /*                         -------- */
    /*     IN THIS ALGORITHM, DEL(X) IS THE FUNCTION DEFINED BY */
    /*     LN(GAMMA(X)) = (X - 0.5)*LN(X) - X + 0.5*LN(2*PI) + DEL(X). */
    /* ----------------------------------------------------------------------- */

    /* Initialized data */
    const C0: f64 = 0.0833333333333333;
    const C1: f64 = -0.00277777777760991;
    const C2: f64 = 7.9365066682539e-4;
    const C3: f64 = -5.9520293135187e-4;
    const C4: f64 = 8.37308034031215e-4;
    const C5: f64 = -0.00165322962780713;

    let c: f64;
    let d: f64;
    let h: f64;
    let t: f64;
    let u: f64;
    let v: f64;
    let mut w: f64;
    let x: f64;
    let x2: f64;
    let s3: f64;
    let s5: f64;
    let s7: f64;
    let s9: f64;
    let s11: f64;

    /* ------------------------ */
    if a > b {
        h = b / a;
        c = 1.0 / (h + 1.0);
        x = h / (h + 1.0);
        d = a + (b - 0.5);
    } else {
        h = a / b;
        c = h / (h + 1.0);
        x = 1.0 / (h + 1.0);
        d = b + (a - 0.5);
    }

    /* Set s<n> = (1 - x^n)/(1 - x) : */

    x2 = x * x;
    s3 = x + x2 + 1.0;
    s5 = x2.mul_add(s3, x + 1.0);
    s7 = x2.mul_add(s5, x + 1.0);
    s9 = x2.mul_add(s7, x + 1.0);
    s11 = x2.mul_add(s9, x + 1.0);

    /* w := Del(b) - Del(a + b) */

    t = 1.0 / (b * b);

    // Compensated Horner Scheme
    let mut chs_s: f64 = C5 * s11;
    let mut chs_c: f64 = 0.0;
    for &coeff in &[C4 * s9, C3 * s7, C2 * s5, C1 * s3, C0] {
        let (p, p_err) = two_prod(chs_s, t);
        let (s, s_err) = two_sum(p, coeff);
        chs_s = s;
        let (c_prod, c_prod_err) = two_prod(chs_c, t);
        let (c_sum, c_sum_err) = two_sum(c_prod, p_err + s_err);
        chs_c = c_sum + (c_prod_err + c_sum_err);
    }
    w = chs_s + chs_c;
    w *= c / b;

    /*                    COMBINE THE RESULTS */

    u = d * (a / b).ln_1p();
    v = a * (b.ln() - 1.0);
    if u > v {
        return w - v - u;
    } else {
        return w - u - v;
    }
}

/// Regularized incomplete beta - I_x(a,b)
pub fn betainc(a: f64, b: f64, x: f64, regularized: bool) -> PMFResult<f64> {

    // Input(s)
    if a <= 0.0 {
        return Err(PMFError::value("Parameter 'a' must be > 0.0."));
    }

    if b <= 0.0 {
        return Err(PMFError::value("Parameter 'b' must be > 0.0."));
    }

    if x < 0.0 || x > 1.0 {
        return Err(PMFError::value("Parameter 'x' must be within [0; 1]"));
    }

    if !x.is_finite() {
        return Ok(NAN);
    }
    if !a.is_finite() && !b.is_finite() {
        return Ok(if x < 0.5 { 0.0 } else if x > 0.5 { 1.0 } else { 0.5 });
    }
    if !a.is_finite() {
        return Ok(if x < 1.0 { 0.0 } else {1.0});
    }
    if !b.is_finite() {
        return Ok(if x > 0.0 { 1.0 } else { 0.0 });
    }

    // Engine
    let result: f64 = betainc_engine(a, b, x, 1.0 - x, regularized)?;

    // Output(s)
    return Ok(result);
}

// PYTHON
//-----------------------------------------------------------------------------#
/// # Incomplete Beta [betainc]
/// Calculates the value of the (non-)regularized incomplete beta function, which is a generalization of
/// the Beta function, using the algorithm described in "*Algorithm 708: Significant Digit Computation of
/// the Incomplete Beta Function Ratios*" by Armido R. Didonato and Alfred H. Morris, Jr.
/// 
/// The implemented incomplete beta function is a conversion to Rust of a stand-alone C implementation
/// of the TOMS708 algorithm, which was originally a Fortran77 program by Armido Didonato and Alfred
/// Morris, Jr. It was later updated by John Burkardt and converted to a C file for the R project.
/// 
/// The stand-alone C implementation of the TOMS708 algorithm shared in [rikhuijzer's GitHub](https://github.com/rikhuijzer/toms708.c)
/// is an updated version of R's C file that aims to be more readable.
///  
/// ## Mathematical Definition
/// The function `betainc(a, b, x)` is defined as:
/// 
/// ![betainc(a, b, x, False)](https://latex.codecogs.com/svg.image?\text{betainc}(a,b,x,\text{False})=B_x(a,b)=\int_{0}^{x}t^{a-1}(1-t)^{b-1}\,dt)
/// 
/// ![betainc(a, b, x, True)](https://latex.codecogs.com/svg.image?\text{betainc}(a,b,x,\text{True})=\frac{B_x(a,b)}{B(a,b)}=\frac{1}{B(a,b)}\times\int_{0}^{x}t^{a-1}(1-t)^{b-1}\,dt)
///
/// ## Arguments
/// * `a` — Input value of type `f64`.
/// * `b` — Input value of type `f64`.
/// * `x` — Input value of type `f64`.
/// * `regularized` — Input value of type `bool` (default: True).
/// 
/// ## Returns
/// By default, it returns the value of the regularized incomplete Beta function given the parameters `a`, `b` and `x` as a `f64`.
/// If `regularized = False`, it returns the value of the non-regularized incomplete Beta function given the parameters `a`, `b` and `x` as a `f64`.
///
/// ## Examples
/// ```
/// >>> from rustylab import special as sp
/// 
/// >>> sp.betainc(1, 20, 0.1)
/// 0.8784233454094307
///
/// >>> sp.betainc(1.5, 5, 0.765)
/// 0.998260535091569
///
/// >>> sp.betainc(20, 1, 0.5)
/// 9.5367431640625e-07
/// ```
/// 
/// ## References
/// * [Incomplete Beta Function](https://en.wikipedia.org/wiki/Beta_function#Incomplete_beta_function)
/// * [Digital Library of Mathematical Functions](https://dlmf.nist.gov/8.17#SS5.p1)
/// * [Algorithm 708: Significant Digit Computation of the Incomplete Beta Function Ratios](https://doi.org/10.1145/131766.131776)
/// * [Fortran90 - TOMS708](https://people.sc.fsu.edu/~jburkardt/f_src/toms708/toms708.html)
/// * [Fortran90 - Licence](https://opensource.org/license/MIT)
/// * [Stand-alone implementation of TOMS708 in C](https://github.com/rikhuijzer/toms708.c)
/// * [Stand-alone implementation of TOMS708 in C - Licence](https://opensource.org/license/MIT)
/// * [Horner's method](https://en.wikipedia.org/wiki/Horner%27s_method)
/// * [Compensated Horner Scheme](https://doi.org/10.4230/DagSemProc.05391.3)
#[pyfunction(name = "betainc")]
#[pyo3(signature = (a, b, x, regularized = true))]
pub fn betainc_py(
    py: Python<'_>,
    a: Arg<f64>,
    b: Arg<f64>,
    x: Arg<f64>,
    regularized: bool,
) -> PyResult<Py<PyAny>> {
    broadcast3(py, a, b, x, move |a: f64, b: f64, x: f64| betainc(a, b, x, regularized))
}

//-----------------------------------------------------------------------------#
// ---- POLARS EXPRESSION PLUGIN
//-----------------------------------------------------------------------------#
#[derive(Deserialize)]
struct BetaincKwargs {
    regularized: bool,
}

#[polars_expr(output_type = Float64)]
fn special_betainc_expr(inputs: &[Series], kwargs: BetaincKwargs) -> PolarsResult<Series> {
    let regularized: bool = kwargs.regularized;
    broadcast3_series(
        inputs[0].name().as_str(),
        &inputs[0],
        &inputs[1],
        &inputs[2],
        move |a: f64, b: f64, x: f64| betainc(a, b, x, regularized),
    )
}