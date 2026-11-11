// The coefficients keep every digit they were published or derived with, so
// they can be checked against their sources; the compiler rounds them.
#![allow(clippy::excessive_precision)]

//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::sync::Arc;
use crate::pyerr::PMFResult;
use crate::integrate::ode::common::{min_step, Core, Tol, MAX_FACTOR, MIN_FACTOR, SAFETY, TOO_SMALL};
use crate::integrate::ode::dense::{Interp, Nested, Poly};
use crate::integrate::ode::scalar::{lincomb, rms, Scalar};
use crate::integrate::ode::system::System;

//-----------------------------------------------------------------------------#
// ---- EXPLICIT RUNGE-KUTTA PAIRS
//-----------------------------------------------------------------------------#
// Three embedded pairs, each stepping with its higher-order formula (local
// extrapolation) and controlling the step by the difference to the lower one:
//
// * RK23, Bogacki & Shampine's 3(2) pair, with the cubic Hermite interpolant
//   its first-same-as-last stage makes free;
// * RK45, Dormand & Prince's 5(4) pair, with the 4th-order interpolant of
//   Hairer, Nørsett & Wanner (*Solving ODEs I*, Sec. II.6);
// * DOP853, Hairer's 8th-order Dormand-Prince method with its 5th- and
//   3rd-order estimators blended (ibid., Sec. II.10) and its 7th-order
//   interpolant, which costs three more stages.
//
// Every coefficient below was checked against the order conditions of all
// rooted trees up to the method's order, in 50-digit arithmetic.
//
// The controller is the standard one: accept when the RMS norm of the scaled
// error is at most 1, and scale the step by `0.9·err^(-1/(q+1))`, held to
// [0.2, 10], `q` the order of the error estimate; after a rejection the step
// is not allowed to grow on the next accepted step.

// RUST
//-----------------------------------------------------------------------------#
/// A pair with a polynomial interpolant `Σ_k (h Σ_j p[j][k] k_j) θ^(k+1)`.
struct Tableau {
    c: &'static [f64],
    /// Row `i` holds `a[i][0..i]`.
    a: &'static [&'static [f64]],
    b: &'static [f64],
    /// `b - b̂` over the stages and the final, first-same-as-last one.
    e: &'static [f64],
    /// The interpolant's weights, one row per stage (the last for `f(t+h)`).
    p: &'static [&'static [f64]],
    err_order: usize,
}

const RK23: Tableau = Tableau {
    c: &[0.0, 1.0 / 2.0, 3.0 / 4.0],
    a: &[&[], &[1.0 / 2.0], &[0.0, 3.0 / 4.0]],
    b: &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0],
    e: &[5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 1.0 / 8.0],
    // Cubic Hermite through (y0, f0) and (y1, f1): θ: e1; θ²: 3b - 2e1 - e4;
    // θ³: e1 + e4 - 2b
    p: &[
        &[1.0, -4.0 / 3.0, 5.0 / 9.0],
        &[0.0, 1.0, -2.0 / 3.0],
        &[0.0, 4.0 / 3.0, -8.0 / 9.0],
        &[0.0, -1.0, 1.0],
    ],
    err_order: 2,
};

const RK45: Tableau = Tableau {
    c: &[0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0],
    a: &[
        &[],
        &[1.0 / 5.0],
        &[3.0 / 40.0, 9.0 / 40.0],
        &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
        &[9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0],
    ],
    b: &[35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
    e: &[71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0],
    p: &[
        &[1.0, -8048581381.0 / 2820520608.0, 8663915743.0 / 2820520608.0, -12715105075.0 / 11282082432.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[0.0, 131558114200.0 / 32700410799.0, -68118460800.0 / 10900136933.0, 87487479700.0 / 32700410799.0],
        &[0.0, -1754552775.0 / 470086768.0, 14199869525.0 / 1410260304.0, -10690763975.0 / 1880347072.0],
        &[0.0, 127303824393.0 / 49829197408.0, -318862633887.0 / 49829197408.0, 701980252875.0 / 199316789632.0],
        &[0.0, -282668133.0 / 205662961.0, 2019193451.0 / 616988883.0, -1453857185.0 / 822651844.0],
        &[0.0, 40617522.0 / 29380423.0, -110615467.0 / 29380423.0, 69997945.0 / 29380423.0],
    ],
    err_order: 4,
};

// DOP853: 12 stages, the 13th is f(t + h, y_new), and 14 to 16 serve only the
// interpolant. `A853[i][j]` is a_(i+1)(j+1) of the published tableau.
const N853: usize = 12;
const C853: [f64; 16] = [
    0.0, 0.526001519587677318785587544488e-01, 0.789002279381515978178381316732e-01,
    0.118350341907227396726757197510, 0.281649658092772603273242802490, 1.0 / 3.0, 0.25,
    4.0 / 13.0, 127.0 / 195.0, 0.6, 6.0 / 7.0, 1.0, 1.0, 0.1, 0.2, 7.0 / 9.0,
];
const A853: [[f64; 16]; 16] = {
    let mut a: [[f64; 16]; 16] = [[0.0; 16]; 16];
    a[1][0] = 5.26001519587677318785587544488e-2;
    a[2][0] = 1.97250569845378994544595329183e-2;
    a[2][1] = 5.91751709536136983633785987549e-2;
    a[3][0] = 2.95875854768068491816892993775e-2;
    a[3][2] = 8.87627564304205475450678981324e-2;
    a[4][0] = 2.41365134159266685502369798665e-1;
    a[4][2] = -8.84549479328286085344864962717e-1;
    a[4][3] = 9.24834003261792003115737966543e-1;
    a[5][0] = 3.7037037037037037037037037037e-2;
    a[5][3] = 1.70828608729473871279604482173e-1;
    a[5][4] = 1.25467687566822425016691814123e-1;
    a[6][0] = 3.7109375e-2;
    a[6][3] = 1.70252211019544039314978060272e-1;
    a[6][4] = 6.02165389804559606850219397283e-2;
    a[6][5] = -1.7578125e-2;
    a[7][0] = 3.70920001185047927108779319836e-2;
    a[7][3] = 1.70383925712239993810214054705e-1;
    a[7][4] = 1.07262030446373284651809199168e-1;
    a[7][5] = -1.53194377486244017527936158236e-2;
    a[7][6] = 8.27378916381402288758473766002e-3;
    a[8][0] = 6.24110958716075717114429577812e-1;
    a[8][3] = -3.36089262944694129406857109825;
    a[8][4] = -8.68219346841726006818189891453e-1;
    a[8][5] = 2.75920996994467083049415600797e1;
    a[8][6] = 2.01540675504778934086186788979e1;
    a[8][7] = -4.34898841810699588477366255144e1;
    a[9][0] = 4.77662536438264365890433908527e-1;
    a[9][3] = -2.48811461997166764192642586468;
    a[9][4] = -5.90290826836842996371446475743e-1;
    a[9][5] = 2.12300514481811942347288949897e1;
    a[9][6] = 1.52792336328824235832596922938e1;
    a[9][7] = -3.32882109689848629194453265587e1;
    a[9][8] = -2.03312017085086261358222928593e-2;
    a[10][0] = -9.3714243008598732571704021658e-1;
    a[10][3] = 5.18637242884406370830023853209;
    a[10][4] = 1.09143734899672957818500254654;
    a[10][5] = -8.14978701074692612513997267357;
    a[10][6] = -1.85200656599969598641566180701e1;
    a[10][7] = 2.27394870993505042818970056734e1;
    a[10][8] = 2.49360555267965238987089396762;
    a[10][9] = -3.0467644718982195003823669022;
    a[11][0] = 2.27331014751653820792359768449;
    a[11][3] = -1.05344954667372501984066689879e1;
    a[11][4] = -2.00087205822486249909675718444;
    a[11][5] = -1.79589318631187989172765950534e1;
    a[11][6] = 2.79488845294199600508499808837e1;
    a[11][7] = -2.85899827713502369474065508674;
    a[11][8] = -8.87285693353062954433549289258;
    a[11][9] = 1.23605671757943030647266201528e1;
    a[11][10] = 6.43392746015763530355970484046e-1;
    a[13][0] = 5.61675022830479523392909219681e-2;
    a[13][6] = 2.53500210216624811088794765333e-1;
    a[13][7] = -2.46239037470802489917441475441e-1;
    a[13][8] = -1.24191423263816360469010140626e-1;
    a[13][9] = 1.5329179827876569731206322685e-1;
    a[13][10] = 8.20105229563468988491666602057e-3;
    a[13][11] = 7.56789766054569976138603589584e-3;
    a[13][12] = -8.298e-3;
    a[14][0] = 3.18346481635021405060768473261e-2;
    a[14][5] = 2.83009096723667755288322961402e-2;
    a[14][6] = 5.35419883074385676223797384372e-2;
    a[14][7] = -5.49237485713909884646569340306e-2;
    a[14][10] = -1.08347328697249322858509316994e-4;
    a[14][11] = 3.82571090835658412954920192323e-4;
    a[14][12] = -3.40465008687404560802977114492e-4;
    a[14][13] = 1.41312443674632500278074618366e-1;
    a[15][0] = -4.28896301583791923408573538692e-1;
    a[15][5] = -4.69762141536116384314449447206;
    a[15][6] = 7.68342119606259904184240953878;
    a[15][7] = 4.06898981839711007970213554331;
    a[15][8] = 3.56727187455281109270669543021e-1;
    a[15][12] = -1.39902416515901462129418009734e-3;
    a[15][13] = 2.9475147891527723389556272149;
    a[15][14] = -9.15095847217987001081870187138;
    a
};
const B853: [f64; N853] = [
    5.42937341165687622380535766363e-2, 0.0, 0.0, 0.0, 0.0, 4.45031289275240888144113950566,
    1.89151789931450038304281599044, -5.8012039600105847814672114227, 3.1116436695781989440891606237e-1,
    -1.52160949662516078556178806805e-1, 2.01365400804030348374776537501e-1, 4.47106157277725905176885569043e-2,
];
/// The 5th-order estimator's weights.
const E5: [f64; N853] = [
    0.1312004499419488073250102996e-01, 0.0, 0.0, 0.0, 0.0, -0.1225156446376204440720569753e+01,
    -0.4957589496572501915214079952, 0.1664377182454986536961530415e+01, -0.3503288487499736816886487290,
    0.3341791187130174790297318841, 0.8192320648511571246570742613e-01, -0.2235530786388629525884427845e-01,
];
/// The 3rd-order formula's weights; its estimator is `b - BHH`.
const BHH: [f64; N853] = [
    0.244094488188976377952755905512, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.733846688281611857341361741547,
    0.0, 0.0, 0.220588235294117647058823529412e-01,
];
/// The interpolant's four upper coefficient vectors, over all 16 stages.
const D853: [[f64; 16]; 4] = [
    [
        -0.84289382761090128651353491142e+01, 0.0, 0.0, 0.0, 0.0, 0.56671495351937776962531783590,
        -0.30689499459498916912797304727e+01, 0.23846676565120698287728149680e+01,
        0.21170345824450282767155149946e+01, -0.87139158377797299206789907490,
        0.22404374302607882758541771650e+01, 0.63157877876946881815570249290,
        -0.88990336451333310820698117400e-01, 0.18148505520854727256656404962e+02,
        -0.91946323924783554000451984436e+01, -0.44360363875948939664310572000e+01,
    ],
    [
        0.10427508642579134603413151009e+02, 0.0, 0.0, 0.0, 0.0, 0.24228349177525818288430175319e+03,
        0.16520045171727028198505394887e+03, -0.37454675472269020279518312152e+03,
        -0.22113666853125306036270938578e+02, 0.77334326684722638389603898808e+01,
        -0.30674084731089398182061213626e+02, -0.93321305264302278729567221706e+01,
        0.15697238121770843886131091075e+02, -0.31139403219565177677282850411e+02,
        -0.93529243588444783865713862664e+01, 0.35816841486394083752465898540e+02,
    ],
    [
        0.19985053242002433820987653617e+02, 0.0, 0.0, 0.0, 0.0, -0.38703730874935176555105901742e+03,
        -0.18917813819516756882830838328e+03, 0.52780815920542364900561016686e+03,
        -0.11573902539959630126141871134e+02, 0.68812326946963000169666922661e+01,
        -0.10006050966910838403183860980e+01, 0.77771377980534432092869265740,
        -0.27782057523535084065932004339e+01, -0.60196695231264120758267380846e+02,
        0.84320405506677161018159903784e+02, 0.11992291136182789328035130030e+02,
    ],
    [
        -0.25693933462703749003312586129e+02, 0.0, 0.0, 0.0, 0.0, -0.15418974869023643374053993627e+03,
        -0.23152937917604549567536039109e+03, 0.35763911791061412378285349910e+03,
        0.93405324183624310003907691704e+02, -0.37458323136451633156875139351e+02,
        0.10409964950896230045147246184e+03, 0.29840293426660503123344363579e+02,
        -0.43533456590011143754432175058e+02, 0.96324553959188282948394950600e+02,
        -0.39177261675615439165231486172e+02, -0.14972683625798562581422125276e+03,
    ],
];

/// Which pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Rk23,
    Rk45,
    Dop853,
}

impl Method {
    /// The order of the error estimate, which sets the controller's exponent.
    pub fn err_order(self) -> usize {
        match self {
            Method::Rk23 => RK23.err_order,
            Method::Rk45 => RK45.err_order,
            Method::Dop853 => 7,
        }
    }

    fn stages(self) -> usize {
        match self {
            Method::Rk23 => RK23.c.len(),
            Method::Rk45 => RK45.c.len(),
            Method::Dop853 => N853,
        }
    }

    fn c(self, i: usize) -> f64 {
        match self {
            Method::Rk23 => RK23.c[i],
            Method::Rk45 => RK45.c[i],
            Method::Dop853 => C853[i],
        }
    }

    fn a(self, i: usize, j: usize) -> f64 {
        match self {
            Method::Rk23 => RK23.a[i][j],
            Method::Rk45 => RK45.a[i][j],
            Method::Dop853 => A853[i][j],
        }
    }

    fn b(self, j: usize) -> f64 {
        match self {
            Method::Rk23 => RK23.b[j],
            Method::Rk45 => RK45.b[j],
            Method::Dop853 => B853[j],
        }
    }
}

/// `base + h·Σ_j w(j)·k_j` over the first `m` stages, or `h·Σ_j w(j)·k_j`
/// without a `base`; stages with a zero weight are skipped. One pass over the
/// components (see `lincomb`), each summed in stage order.
fn combine<S: Scalar>(k: &[Vec<S>], m: usize, w: impl Fn(usize) -> f64, base: Option<&[S]>, h: f64) -> Vec<S> {
    let terms: Vec<(&[S], f64)> = k.iter().take(m).enumerate()
        .map(|(j, kj): (usize, &Vec<S>)| (kj.as_slice(), w(j)))
        .filter(|&(_, wj): &(&[S], f64)| wj != 0.0)
        .collect();
    lincomb(base, h, &terms, k[0].len())
}

/// One explicit pair's state.
pub struct Rk<S> {
    method: Method,
    t: f64,
    y: Vec<S>,
    /// `f(t, y)`.
    f: Vec<S>,
    t_bound: f64,
    direction: f64,
    tol: Tol,
    max_step: f64,
    h_abs: f64,
    /// The last step: where it started, its signed size and its stages
    /// (the last of them `f` at its end).
    t_old: f64,
    y_old: Vec<S>,
    h: f64,
    k: Vec<Vec<S>>,
}

impl<S: Scalar> Rk<S> {
    /// `f0 = f(t0, y0)`; `h_abs` the first step to try.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        method: Method, t0: f64, y0: Vec<S>, f0: Vec<S>, t_bound: f64, tol: Tol, max_step: f64, h_abs: f64,
    ) -> Self {
        let direction: f64 = if t_bound >= t0 { 1.0 } else { -1.0 };
        Self {
            method, t: t0, y_old: y0.clone(), y: y0, f: f0, t_bound, direction, tol, max_step, h_abs,
            t_old: t0, h: 0.0, k: vec![],
        }
    }

    /// The stages of a step of size `h` from `(t, y)`, `k[0] = f`, and the
    /// solution at its end.
    fn stages(&self, sys: &mut dyn System<S>, h: f64) -> PMFResult<(Vec<Vec<S>>, Vec<S>)> {
        let m: Method = self.method;
        let s: usize = m.stages();
        let mut k: Vec<Vec<S>> = Vec::with_capacity(s + 1);
        k.push(self.f.clone());
        for i in 1..s {
            let yi: Vec<S> = combine(&k, i, |j: usize| m.a(i, j), Some(&self.y), h);
            k.push(sys.rhs(self.t + m.c(i) * h, &yi)?);
        }
        let y_new: Vec<S> = combine(&k, s, |j: usize| m.b(j), Some(&self.y), h);
        Ok((k, y_new))
    }

    /// The scaled error norm of a step whose stages, `f(t + h)` included,
    /// are `k`.
    fn error_norm(&self, k: &[Vec<S>], h: f64, scale: &[f64]) -> f64 {
        match self.method {
            Method::Rk23 | Method::Rk45 => {
                let e: &[f64] = if self.method == Method::Rk23 { RK23.e } else { RK45.e };
                rms(&combine(k, k.len(), |j: usize| e[j], None, h), scale)
            }
            Method::Dop853 => {
                // The 5th-order estimate, damped where the 3rd-order one is
                // much larger: |h|·E5² / sqrt(E5² + 0.01·E3²), RMS-normed
                let err5: Vec<S> = combine(k, N853, |j: usize| E5[j], None, 1.0);
                let err3: Vec<S> = combine(k, N853, |j: usize| B853[j] - BHH[j], None, 1.0);
                let (r5, r3): (f64, f64) = (rms(&err5, scale), rms(&err3, scale));
                if r5 == 0.0 && r3 == 0.0 {
                    return 0.0;
                }
                // |h|·r5² / sqrt(r5² + 0.01·r3²), the ratio formed so neither
                // square can overflow
                let big: f64 = r5.max(0.1 * r3);
                let (a, b): (f64, f64) = (r5 / big, 0.1 * r3 / big);
                h.abs() * r5 * a / (a * a + b * b).sqrt()
            }
        }
    }
}

impl<S: Scalar> Core<S> for Rk<S> {
    fn t(&self) -> f64 {
        self.t
    }

    fn y(&self) -> &[S] {
        &self.y
    }

    fn h_abs(&self) -> f64 {
        self.h_abs
    }

    fn step(&mut self, sys: &mut dyn System<S>) -> PMFResult<Result<(), String>> {
        let t: f64 = self.t;
        let smallest: f64 = min_step(t, self.direction);
        let mut h_abs: f64 = self.h_abs.min(self.max_step).max(smallest);
        let exponent: f64 = -1.0 / (self.method.err_order() as f64 + 1.0);
        let mut rejected: bool = false;
        loop {
            if h_abs < smallest {
                return Ok(Err(TOO_SMALL.into()));
            }
            let mut t_new: f64 = t + self.direction * h_abs;
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
            }
            let h: f64 = t_new - t;
            h_abs = h.abs();
            let (mut k, y_new): (Vec<Vec<S>>, Vec<S>) = self.stages(sys, h)?;
            let f_new: Vec<S> = sys.rhs(t_new, &y_new)?;
            k.push(f_new);
            let scale: Vec<f64> = self.tol.scale2(&self.y, &y_new);
            let err: f64 = self.error_norm(&k, h, &scale);
            if err < 1.0 {
                let mut factor: f64 = if err == 0.0 { MAX_FACTOR } else { MAX_FACTOR.min(SAFETY * err.powf(exponent)) };
                if rejected {
                    factor = factor.min(1.0);
                }
                self.h_abs = h_abs * factor;
                self.t_old = t;
                self.h = h;
                self.y_old = std::mem::replace(&mut self.y, y_new);
                self.f = k.last().expect("f(t + h)").clone();
                self.k = k;
                self.t = t_new;
                return Ok(Ok(()));
            }
            // Rejected; NaN errors land here too, and shrink the step
            h_abs *= MIN_FACTOR.max(SAFETY * err.powf(exponent));
            if h_abs.is_nan() {
                h_abs = MIN_FACTOR * h.abs();
            }
            rejected = true;
        }
    }

    fn dense(&mut self, sys: &mut dyn System<S>) -> PMFResult<Arc<dyn Interp<S>>> {
        let h: f64 = self.h;
        match self.method {
            Method::Rk23 | Method::Rk45 => {
                let p: &[&[f64]] = if self.method == Method::Rk23 { RK23.p } else { RK45.p };
                let q: Vec<Vec<S>> = (0..p[0].len())
                    .map(|m: usize| combine(&self.k, self.k.len(), |j: usize| p[j][m], None, h))
                    .collect();
                Ok(Arc::new(Poly { t_old: self.t_old, h, y_old: self.y_old.clone(), q }))
            }
            Method::Dop853 => {
                // The three extra stages, then the nested coefficients
                let mut k: Vec<Vec<S>> = self.k.clone();
                for i in 13..16 {
                    let yi: Vec<S> = combine(&k, i, |j: usize| A853[i][j], Some(&self.y_old), h);
                    k.push(sys.rhs(self.t_old + C853[i] * h, &yi)?);
                }
                let n: usize = self.y.len();
                let delta: Vec<S> = (0..n).map(|i: usize| self.y[i] - self.y_old[i]).collect();
                let f1: Vec<S> = (0..n).map(|i: usize| k[0][i].scale(h) - delta[i]).collect();
                let f2: Vec<S> = (0..n).map(|i: usize| delta[i].scale(2.0) - (k[12][i] + k[0][i]).scale(h)).collect();
                let mut f: Vec<Vec<S>> = vec![delta, f1, f2];
                for d in &D853 {
                    f.push(combine(&k, 16, |j: usize| d[j], None, h));
                }
                Ok(Arc::new(Nested { t_old: self.t_old, h, y_old: self.y_old.clone(), f }))
            }
        }
    }
}
