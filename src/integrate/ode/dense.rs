//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use std::sync::Arc;
use crate::integrate::ode::scalar::Scalar;

//-----------------------------------------------------------------------------#
// ---- INTERPOLANTS OVER ONE STEP
//-----------------------------------------------------------------------------#
// Each solver describes the solution over its last step by a polynomial; these
// are the forms they use. All of them extrapolate outside their step, as a
// polynomial does; `OdeSolution` picks the step a time belongs to.

// RUST
//-----------------------------------------------------------------------------#
/// `y(t)` over one step.
pub trait Interp<S>: Send + Sync {
    /// The number of components.
    fn len(&self) -> usize;
    /// `y(t)` into `out`, which holds `len()` values.
    fn eval(&self, t: f64, out: &mut [S]);
}

/// An interpolant together with the step it covers.
#[derive(Clone)]
pub struct Segment<S> {
    pub t_old: f64,
    pub t: f64,
    pub interp: Arc<dyn Interp<S>>,
}

impl<S: Scalar> Segment<S> {
    pub fn at(&self, t: f64) -> Vec<S> {
        let mut out: Vec<S> = vec![S::ZERO; self.interp.len()];
        self.interp.eval(t, &mut out);
        out
    }
}

/// `y_old + Σ_k q_k θ^(k+1)`, `θ = (t - t_old)/h`: the explicit Runge-Kutta
/// pairs and Radau, whose `q_k` already carry their factor of `h`.
pub struct Poly<S> {
    pub t_old: f64,
    pub h: f64,
    pub y_old: Vec<S>,
    pub q: Vec<Vec<S>>,
}

impl<S: Scalar> Interp<S> for Poly<S> {
    fn len(&self) -> usize {
        self.y_old.len()
    }

    fn eval(&self, t: f64, out: &mut [S]) {
        let th: f64 = (t - self.t_old) / self.h;
        for (i, o) in out.iter_mut().enumerate() {
            // Horner on θ·(q_0 + θ·(q_1 + ...))
            let mut acc: S = S::ZERO;
            for qk in self.q.iter().rev() {
                acc = (acc + qk[i]).scale(th);
            }
            *o = self.y_old[i] + acc;
        }
    }
}

/// DOP853's interpolant, in the nested form its coefficients are given for:
/// `y_old + θ(f_0 + θ'(f_1 + θ(f_2 + θ'(f_3 + θ(f_4 + θ'(f_5 + θ f_6))))))`
/// with `θ' = 1 - θ`.
pub struct Nested<S> {
    pub t_old: f64,
    pub h: f64,
    pub y_old: Vec<S>,
    pub f: Vec<Vec<S>>,
}

impl<S: Scalar> Interp<S> for Nested<S> {
    fn len(&self) -> usize {
        self.y_old.len()
    }

    fn eval(&self, t: f64, out: &mut [S]) {
        let th: f64 = (t - self.t_old) / self.h;
        let th1: f64 = 1.0 - th;
        for (i, o) in out.iter_mut().enumerate() {
            let mut acc: S = S::ZERO;
            for (k, fk) in self.f.iter().enumerate().rev() {
                acc = (fk[i] + acc).scale(if k % 2 == 0 { th } else { th1 });
            }
            *o = self.y_old[i] + acc;
        }
    }
}

/// Newton's backward form through the last `order + 1` solution values on a
/// grid of spacing `h` ending at `t`: `Σ_m D_m·s(s+1)...(s+m-1)/m!` with
/// `s = (t' - t)/h`, `D_m` the `m`-th backward difference (BDF).
pub struct Backward<S> {
    pub t: f64,
    pub h: f64,
    pub d: Vec<Vec<S>>,
}

impl<S: Scalar> Interp<S> for Backward<S> {
    fn len(&self) -> usize {
        self.d[0].len()
    }

    fn eval(&self, t: f64, out: &mut [S]) {
        // Nested: D_0 + r_1(D_1 + r_2(D_2 + ...)), r_m = (s + m - 1)/m, so
        // the large D_0 is added once, last, instead of each term being
        // rounded against it
        let s: f64 = (t - self.t) / self.h;
        let k: usize = self.d.len() - 1;
        out.copy_from_slice(&self.d[k]);
        for m in (1..=k).rev() {
            let r: f64 = (s + (m - 1) as f64) / m as f64;
            for (o, &v) in out.iter_mut().zip(&self.d[m - 1]) {
                *o = v + o.scale(r);
            }
        }
    }
}

/// The Nordsieck history `Σ_j z_j·((t' - t)/h)^j` (LSODA).
pub struct Nordsieck<S> {
    pub t: f64,
    pub h: f64,
    pub z: Vec<Vec<S>>,
}

impl<S: Scalar> Interp<S> for Nordsieck<S> {
    fn len(&self) -> usize {
        self.z[0].len()
    }

    fn eval(&self, t: f64, out: &mut [S]) {
        let s: f64 = (t - self.t) / self.h;
        for (i, o) in out.iter_mut().enumerate() {
            let mut acc: S = S::ZERO;
            for zj in self.z.iter().rev() {
                acc = acc.scale(s) + zj[i];
            }
            *o = acc;
        }
    }
}

/// The same value everywhere: a step of length zero, or a system with no
/// components.
pub struct Constant<S> {
    pub y: Vec<S>,
}

impl<S: Scalar> Interp<S> for Constant<S> {
    fn len(&self) -> usize {
        self.y.len()
    }

    fn eval(&self, _t: f64, out: &mut [S]) {
        out.copy_from_slice(&self.y);
    }
}
