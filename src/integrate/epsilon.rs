//-----------------------------------------------------------------------------#
// ---- CRATES (RUST)
//-----------------------------------------------------------------------------#
use crate::constants::QUAD_EPSILON_TABLE_LEN;

//-----------------------------------------------------------------------------#
// ---- WYNN'S EPSILON ALGORITHM
//-----------------------------------------------------------------------------#
// Convergence acceleration for the sequence of partial results an adaptive
// integrator produces as it refines towards a singularity. Wynn's table
// `ε_{j+1}(k) = ε_{j-1}(k+1) + 1 / (ε_j(k+1) - ε_j(k))`, started from
// `ε_{-1} = 0` and `ε_0(k) = S_k`, holds in its even columns the Shanks
// transforms of the sequence, which converge much faster than the sequence
// itself for the error expansions such refinement produces.

// RUST
//-----------------------------------------------------------------------------#
/// The sequence so far, and the last three extrapolated values it produced.
#[derive(Debug, Clone, Default)]
pub struct Epsilon {
    seq: Vec<f64>,
    history: Vec<f64>,
}

impl Epsilon {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `s` to the sequence and return the best extrapolated limit with an
    /// estimate of its error.
    ///
    /// The table is rebuilt from the stored sequence on each call, which costs
    /// nothing next to the integrand evaluations between calls. Each even
    /// column offers its newest entry as a candidate, with an error estimate
    /// from its distance to the two neighbouring entries of the column before;
    /// the candidate with the smallest such distance wins. A difference that
    /// vanishes to rounding ends the table there: the sequence has converged
    /// at that column. Until three extrapolated values exist the error is
    /// reported as `f64::MAX`, unless such convergence was seen, since a
    /// single estimate cannot judge itself; afterwards it is the spread of the
    /// latest value against the three before it.
    pub fn push(&mut self, s: f64) -> (f64, f64) {
        self.seq.push(s);
        if self.seq.len() > QUAD_EPSILON_TABLE_LEN {
            // Drop the two oldest, so the newest element keeps its column parity
            self.seq.drain(..2);
        }
        let n: usize = self.seq.len();
        if n < 3 {
            return (s, f64::MAX);
        }

        let mut best: f64 = s;
        let mut best_err: f64 = f64::MAX;
        let mut converged: bool = false;

        let mut odd_prev: Vec<f64> = vec![0.0; n + 1];
        let mut even: Vec<f64> = self.seq.clone();
        'columns: loop {
            // Odd column from `even`, then the next even column from it
            if even.len() < 3 {
                break;
            }
            let mut odd: Vec<f64> = Vec::with_capacity(even.len() - 1);
            for k in 0..even.len() - 1 {
                let d: f64 = even[k + 1] - even[k];
                let scale: f64 = even[k + 1].abs().max(even[k].abs());
                if d == 0.0 || d.abs() <= 2.0 * f64::EPSILON * scale {
                    if k + 2 == even.len() {
                        // The newest two entries agree: converged here
                        let tail: f64 = even[k + 1];
                        let err: f64 = d.abs();
                        if err <= best_err {
                            best = tail;
                            best_err = err;
                        }
                        converged = true;
                    }
                    break 'columns;
                }
                odd.push(odd_prev[k + 1] + 1.0 / d);
            }
            let mut next: Vec<f64> = Vec::with_capacity(odd.len() - 1);
            for k in 0..odd.len() - 1 {
                let d: f64 = odd[k + 1] - odd[k];
                if d == 0.0 || !d.is_finite() {
                    break 'columns;
                }
                next.push(even[k + 1] + 1.0 / d);
            }
            let m: usize = next.len();
            let candidate: f64 = next[m - 1];
            if !candidate.is_finite() {
                break;
            }
            // Its distance to the neighbouring entries of the even column before
            let err: f64 = (candidate - even[m]).abs() + (candidate - even[m + 1]).abs();
            if err < best_err {
                best = candidate;
                best_err = err;
            }
            odd_prev = odd;
            even = next;
        }

        self.history.push(best);
        if self.history.len() > 4 {
            self.history.remove(0);
        }
        let err: f64 = if self.history.len() == 4 {
            let r: f64 = best;
            self.history[..3].iter().map(|h: &f64| (r - h).abs()).sum()
        } else if converged {
            best_err
        } else {
            f64::MAX
        };
        (best, err.max(5.0 * f64::EPSILON * best.abs()))
    }
}
