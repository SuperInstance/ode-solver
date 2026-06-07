//! # ode-solver
//!
//! Ordinary differential equation solvers: Euler, RK4, Adams-Bashforth, adaptive step size.
//!
//! ## Modules
//! - `euler` — Forward and improved Euler methods
//! - `rk4` — Classical 4th-order Runge-Kutta
//! - `adams` — Adams-Bashforth multistep methods
//! - `adaptive` — Adaptive step-size control (Dormand-Prince embedding)
//! - `system` — ODE system solvers for vector-valued problems

pub mod euler;
pub mod rk4;
pub mod adams;
pub mod adaptive;
pub mod system;

/// A function f(t, y) defining an ODE y' = f(t, y).
pub type OdeFn = fn(f64, f64) -> f64;

/// A function f(t, y) for a system of ODEs.
pub type OdeSystemFn = fn(f64, &[f64]) -> Vec<f64>;

/// Solution result containing time points and corresponding y values.
#[derive(Debug, Clone)]
pub struct OdeSolution {
    pub t: Vec<f64>,
    pub y: Vec<f64>,
}

/// Solution result for a system of ODEs.
#[derive(Debug, Clone)]
pub struct SystemSolution {
    pub t: Vec<f64>,
    pub y: Vec<Vec<f64>>,
}
