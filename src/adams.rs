//! Adams-Bashforth multistep methods (orders 1-4).

use crate::{OdeFn, OdeSolution};

/// Adams-Bashforth order 1 (equivalent to forward Euler).
pub fn ab1(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64) -> OdeSolution {
    ab_multistep(f, t0, y0, tf, h, 1)
}

/// Adams-Bashforth order 2.
pub fn ab2(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64) -> OdeSolution {
    ab_multistep(f, t0, y0, tf, h, 2)
}

/// Adams-Bashforth order 3.
pub fn ab3(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64) -> OdeSolution {
    ab_multistep(f, t0, y0, tf, h, 3)
}

/// Adams-Bashforth order 4.
pub fn ab4(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64) -> OdeSolution {
    ab_multistep(f, t0, y0, tf, h, 4)
}

fn ab_multistep(f: OdeFn, t0: f64, y0: f64, tf: f64, h: f64, order: usize) -> OdeSolution {
    (1..=4).contains(&order);

    // Bootstrap with RK4
    let n_boot = order - 1;
    let mut t = vec![t0];
    let mut y = vec![y0];
    let mut f_vals = vec![f(t0, y0)];

    let mut tc = t0;
    let mut yc = y0;

    for _ in 0..n_boot {
        let k1 = f(tc, yc);
        let k2 = f(tc + h / 2.0, yc + h * k1 / 2.0);
        let k3 = f(tc + h / 2.0, yc + h * k2 / 2.0);
        let k4 = f(tc + h, yc + h * k3);
        yc += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        tc += h;
        t.push(tc);
        y.push(yc);
        f_vals.push(f(tc, yc));
    }

    // Adams-Bashforth coefficients: AB_n = h * sum_{j=0}^{n-1} beta_j * f_{n-j}
    // Coefficients for orders 1-4 (divided by common denominator)
    let coeffs: &[&[f64]] = &[
        &[1.0],
        &[3.0 / 2.0, -1.0 / 2.0],
        &[23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0],
        &[55.0 / 24.0, -59.0 / 24.0, 37.0 / 24.0, -9.0 / 24.0],
    ];

    let beta = &coeffs[order - 1];

    while tc + h <= tf + 1e-12 {
        let mut delta = 0.0;
        for (j, &b) in beta.iter().enumerate() {
            let idx = f_vals.len() - 1 - j;
            delta += b * f_vals[idx];
        }
        yc += h * delta;
        tc += h;
        t.push(tc);
        y.push(yc);
        f_vals.push(f(tc, yc));
    }

    OdeSolution { t, y }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exponential(_: f64, y: f64) -> f64 {
        y
    }

    fn stiff_dy(_: f64, y: f64) -> f64 {
        -5.0 * y
    }

    #[test]
    fn test_ab1_exponential() {
        let sol = ab1(exponential, 0.0, 1.0, 1.0, 0.01);
        let exact = f64::exp(1.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 0.05);
    }

    #[test]
    fn test_ab2_exponential() {
        let sol = ab2(exponential, 0.0, 1.0, 1.0, 0.001);
        let exact = f64::exp(1.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 0.01);
    }

    #[test]
    fn test_ab4_exponential() {
        let sol = ab4(exponential, 0.0, 1.0, 1.0, 0.001);
        let exact = f64::exp(1.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 1e-5);
    }

    #[test]
    fn test_ab4_decay() {
        let sol = ab4(stiff_dy, 0.0, 1.0, 1.0, 0.001);
        let exact = f64::exp(-5.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 1e-3);
    }

    #[test]
    fn test_ab_order_convergence() {
        let exact = f64::exp(1.0);
        let e1 = (ab4(exponential, 0.0, 1.0, 1.0, 0.005).y.last().unwrap() - exact).abs();
        let e2 = (ab4(exponential, 0.0, 1.0, 1.0, 0.0025).y.last().unwrap() - exact).abs();
        let ratio = e1 / e2;
        // AB4 should be order 4: ratio ~16
        assert!(ratio > 4.0 && ratio < 64.0, "AB4 ratio: {}", ratio);
    }
}
