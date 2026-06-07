//! Classical 4th-order Runge-Kutta method.

use crate::{OdeFn, OdeSolution};

/// Classical RK4 method for y' = f(t, y).
pub fn rk4(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64) -> OdeSolution {
    let mut t = vec![t0];
    let mut y = vec![y0];
    let mut tc = t0;
    let mut yc = y0;

    while tc + h <= tf + 1e-12 {
        let k1 = f(tc, yc);
        let k2 = f(tc + h / 2.0, yc + h * k1 / 2.0);
        let k3 = f(tc + h / 2.0, yc + h * k2 / 2.0);
        let k4 = f(tc + h, yc + h * k3);
        yc += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        tc += h;
        t.push(tc);
        y.push(yc);
    }

    if (tf - tc).abs() > 1e-14 {
        let hf = tf - tc;
        let k1 = f(tc, yc);
        let k2 = f(tc + hf / 2.0, yc + hf * k1 / 2.0);
        let k3 = f(tc + hf / 2.0, yc + hf * k2 / 2.0);
        let k4 = f(tc + hf, yc + hf * k3);
        yc += hf * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        tc = tf;
        t.push(tc);
        y.push(yc);
    }

    OdeSolution { t, y }
}

/// RK4 with dense output at specified time points.
pub fn rk4_dense(f: OdeFn, t0: f64, y0: f64, h: f64, t_out: &[f64]) -> Vec<f64> {
    let mut results = Vec::with_capacity(t_out.len());
    let mut tc = t0;
    let mut yc = y0;
    let mut idx = 0;

    // Output initial condition
    while idx < t_out.len() && t_out[idx] <= tc + 1e-14 {
        results.push(yc);
        idx += 1;
    }

    loop {
        if tc + h > t_out.last().unwrap_or(&tf_max()) + 1e-12 {
            break;
        }
        let k1 = f(tc, yc);
        let k2 = f(tc + h / 2.0, yc + h * k1 / 2.0);
        let k3 = f(tc + h / 2.0, yc + h * k2 / 2.0);
        let k4 = f(tc + h, yc + h * k3);
        yc += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        tc += h;

        while idx < t_out.len() && t_out[idx] <= tc + 1e-14 {
            results.push(yc);
            idx += 1;
        }
    }

    results
}

fn tf_max() -> f64 {
    1e30
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exponential(_: f64, y: f64) -> f64 {
        y
    }

    fn cosine_deriv(t: f64, _: f64) -> f64 {
        -t.sin()
    }

    #[test]
    fn test_rk4_exponential() {
        let sol = rk4(exponential, 0.0, 1.0, 1.0, 0.1);
        let exact = f64::exp(1.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 5e-6);
    }

    #[test]
    fn test_rk4_cosine() {
        let sol = rk4(cosine_deriv, 0.0, 1.0, 2.0, 0.05);
        let exact = 2.0_f64.cos();
        assert!((sol.y.last().unwrap() - exact).abs() < 1e-7);
    }

    #[test]
    fn test_rk4_convergence_order() {
        let f = exponential;
        let exact = f64::exp(1.0);
        let h1 = 0.1f64;
        let h2 = 0.05f64;
        let sol1 = rk4(f, 0.0, 1.0, 1.0, h1);
        let sol2 = rk4(f, 0.0, 1.0, 1.0, h2);
        let e1 = (sol1.y.last().unwrap() - exact).abs();
        let e2 = (sol2.y.last().unwrap() - exact).abs();
        // RK4 should be 4th order: e2/e1 ≈ (h2/h1)^4 = (1/2)^4 = 1/16
        let ratio = e1 / e2;
        assert!(ratio > 8.0 && ratio < 32.0, "Expected ratio ~16, got {}", ratio);
    }

    #[test]
    fn test_rk4_small_step() {
        let sol = rk4(exponential, 0.0, 1.0, 1.0, 0.001);
        let exact = f64::exp(1.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 1e-10);
    }
}
