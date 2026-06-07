//! Forward and improved (Heun's) Euler methods.

use crate::{OdeFn, OdeSolution};

/// Forward Euler method.
///
/// Solves y' = f(t, y) on [t0, tf] with initial condition y(t0) = y0
/// using fixed step size h.
pub fn forward(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64) -> OdeSolution {
    let mut t = vec![t0];
    let mut y = vec![y0];
    let mut tc = t0;
    let mut yc = y0;

    while tc + h <= tf + 1e-12 {
        yc += h * f(tc, yc);
        tc += h;
        t.push(tc);
        y.push(yc);
    }

    // Final step if needed
    if (tf - tc).abs() > 1e-14 {
        let hf = tf - tc;
        yc += hf * f(tc, yc);
        tc = tf;
        t.push(tc);
        y.push(yc);
    }

    OdeSolution { t, y }
}

/// Improved Euler method (Heun's method, a 2nd-order predictor-corrector).
pub fn improved(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64) -> OdeSolution {
    let mut t = vec![t0];
    let mut y = vec![y0];
    let mut tc = t0;
    let mut yc = y0;

    while tc + h <= tf + 1e-12 {
        let k1 = f(tc, yc);
        let y_pred = yc + h * k1;
        let k2 = f(tc + h, y_pred);
        yc += h * (k1 + k2) / 2.0;
        tc += h;
        t.push(tc);
        y.push(yc);
    }

    if (tf - tc).abs() > 1e-14 {
        let hf = tf - tc;
        let k1 = f(tc, yc);
        let y_pred = yc + hf * k1;
        let k2 = f(tc + hf, y_pred);
        yc += hf * (k1 + k2) / 2.0;
        tc = tf;
        t.push(tc);
        y.push(yc);
    }

    OdeSolution { t, y }
}

/// Backward Euler method (implicit, solved with fixed-point iteration).
pub fn backward(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64, max_iter: usize, tol: f64) -> OdeSolution {
    let mut t = vec![t0];
    let mut y = vec![y0];
    let mut tc = t0;
    let mut yc = y0;

    while tc + h <= tf + 1e-12 {
        let tn = tc + h;
        let mut yn = yc; // initial guess
        for _ in 0..max_iter {
            let yn_new = yc + h * f(tn, yn);
            if (yn_new - yn).abs() < tol {
                yn = yn_new;
                break;
            }
            yn = yn_new;
        }
        yc = yn;
        tc = tn;
        t.push(tc);
        y.push(yc);
    }

    if (tf - tc).abs() > 1e-14 {
        let hf = tf - tc;
        let tn = tf;
        let mut yn = yc;
        for _ in 0..max_iter {
            let yn_new = yc + hf * f(tn, yn);
            if (yn_new - yn).abs() < tol {
                yn = yn_new;
                break;
            }
            yn = yn_new;
        }
        yc = yn;
        tc = tf;
        t.push(tc);
        y.push(yc);
    }

    OdeSolution { t, y }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exponential(t: f64, y: f64) -> f64 {
        let _ = t;
        y
    }

    fn linear(t: f64, y: f64) -> f64 {
        let _ = y;
        t
    }

    #[test]
    fn test_forward_exponential() {
        let sol = forward(exponential, 0.0, 1.0, 1.0, 0.01);
        let exact = f64::exp(1.0);
        // Forward Euler is O(h), so with h=0.01 expect ~1% error
        assert!((sol.y.last().unwrap() - exact).abs() < 0.05);
    }

    #[test]
    fn test_forward_linear() {
        let sol = forward(linear, 0.0, 0.0, 2.0, 0.01);
        let exact = 2.0; // y = t^2/2 at t=2
        assert!((sol.y.last().unwrap() - exact).abs() < 0.02);
    }

    #[test]
    fn test_improved_exponential() {
        let sol = improved(exponential, 0.0, 1.0, 1.0, 0.01);
        let exact = f64::exp(1.0);
        // Improved Euler is O(h^2)
        assert!((sol.y.last().unwrap() - exact).abs() < 0.001);
    }

    #[test]
    fn test_backward_stiff() {
        // y' = -10y, y(0) = 1 => y = e^{-10t}
        let stiff = |_t: f64, y: f64| -10.0 * y;
        let sol = backward(stiff, 0.0, 1.0, 1.0, 0.01, 100, 1e-10);
        let exact = f64::exp(-10.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 0.001);
    }
}
