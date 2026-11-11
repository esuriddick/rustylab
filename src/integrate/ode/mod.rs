//-----------------------------------------------------------------------------#
// ---- MODULE INTEGRATE - ORDINARY DIFFERENTIAL EQUATIONS
//-----------------------------------------------------------------------------#
// `solve_ivp` and its solvers. The methods are written once over real and
// complex states (`scalar`), see the problem through `system`, and share the
// controller pieces and the step driver in `common`.

// SOLVING INITIAL VALUE PROBLEMS
pub mod ivp;
pub mod solver;

// METHODS
pub mod bdf;
pub mod lsoda;
pub mod radau;
pub mod rk;

// SHARED INFRASTRUCTURE
pub mod common;
pub mod dense;
pub mod scalar;
pub mod system;
