//! Adaptive step-size control using embedded Runge-Kutta (Dormand-Prince order 4/5).

use crate::{OdeFn, OdeSolution};

/// Dormand-Prince adaptive RK45 solver.
///
/// Uses embedded 4th/5th order pair for error estimation.
#[allow(clippy::too_many_arguments)]
pub fn rk45_adaptive(
    f: OdeFn,
    t0: f64,
    y0: f64,
    tf: f64,
    tol: f64,
    h_init: f64,
    h_min: f64,
    h_max: f64,
) -> OdeSolution {
    let mut t = vec![t0];
    let mut y = vec![y0];
    let mut tc = t0;
    let mut yc = y0;
    let mut h = h_init.min(h_max).max(h_min);

    // Dormand-Prince coefficients
    let a: [[f64; 7]; 6] = [
        [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0],
        [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0],
        [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0],
        [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0],
    ];

    let b4: [f64; 7] = [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0];
    let b5: [f64; 7] = [5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0, -92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0];
    let c: [f64; 6] = [1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0];

    while tc < tf - 1e-14 {
        h = h.min(tf - tc);
        if h < h_min {
            h = h_min;
        }

        let k1 = f(tc, yc);
        let k2 = f(tc + c[0] * h, yc + h * (a[0][0] * k1));
        let k3 = f(tc + c[1] * h, yc + h * (a[1][0] * k1 + a[1][1] * k2));
        let k4 = f(tc + c[2] * h, yc + h * (a[2][0] * k1 + a[2][1] * k2 + a[2][2] * k3));
        let k5 = f(tc + c[3] * h, yc + h * (a[3][0] * k1 + a[3][1] * k2 + a[3][2] * k3 + a[3][3] * k4));
        let k6 = f(tc + c[4] * h, yc + h * (a[4][0] * k1 + a[4][1] * k2 + a[4][2] * k3 + a[4][3] * k4 + a[4][4] * k5));
        let k7 = f(tc + c[5] * h, yc + h * (a[5][0] * k1 + a[5][1] * k2 + a[5][2] * k3 + a[5][3] * k4 + a[5][4] * k5 + a[5][5] * k6));

        let ks = [k1, k2, k3, k4, k5, k6, k7];

        let y4: f64 = b4.iter().zip(ks.iter()).map(|(&b, &k)| b * k).sum();
        let y5: f64 = b5.iter().zip(ks.iter()).map(|(&b, &k)| b * k).sum();

        let err = (h * (y4 - y5)).abs();
        let err_norm = err.max(1e-10);

        if err_norm <= tol {
            yc += h * y4;
            tc += h;
            t.push(tc);
            y.push(yc);
        }

        // Adjust step size
        let safety = 0.9;
        let order = 4.0_f64;
        let factor = safety * (tol / err_norm).powf(1.0 / order);
        h = (h * factor).clamp(h_min, h_max);
    }

    OdeSolution { t, y }
}

/// Simple adaptive solver using step doubling technique.
pub fn step_doubling(
    f: OdeFn,
    t0: f64,
    y0: f64,
    tf: f64,
    tol: f64,
    h_init: f64,
) -> OdeSolution {
    let mut t = vec![t0];
    let mut y = vec![y0];
    let mut tc = t0;
    let mut yc = y0;
    let mut h = h_init;

    while tc < tf - 1e-14 {
        h = h.min(tf - tc);

        // One full step
        let k1 = f(tc, yc);
        let k2 = f(tc + h / 2.0, yc + h * k1 / 2.0);
        let k3 = f(tc + h / 2.0, yc + h * k2 / 2.0);
        let k4 = f(tc + h, yc + h * k3);
        let y1 = yc + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;

        // Two half steps
        let hh = h / 2.0;
        let k1a = f(tc, yc);
        let k2a = f(tc + hh / 2.0, yc + hh * k1a / 2.0);
        let k3a = f(tc + hh / 2.0, yc + hh * k2a / 2.0);
        let k4a = f(tc + hh, yc + hh * k3a);
        let ym = yc + hh * (k1a + 2.0 * k2a + 2.0 * k3a + k4a) / 6.0;

        let k1b = f(tc + hh, ym);
        let k2b = f(tc + hh + hh / 2.0, ym + hh * k1b / 2.0);
        let k3b = f(tc + hh + hh / 2.0, ym + hh * k2b / 2.0);
        let k4b = f(tc + h, ym + hh * k3b);
        let y2 = ym + hh * (k1b + 2.0 * k2b + 2.0 * k3b + k4b) / 6.0;

        // Error estimate (Richardson extrapolation)
        let err = (y2 - y1).abs() / 15.0;

        if err < tol || h < 1e-12 {
            // Accept: use Richardson extrapolation for better estimate
            yc = y2 + (y2 - y1) / 15.0;
            tc += h;
            t.push(tc);
            y.push(yc);
        }

        // Adjust step size
        if err > 1e-15 {
            let factor = 0.9 * (tol / err).powf(0.2);
            h *= factor.clamp(0.1, 5.0);
        } else {
            h *= 2.0;
        }
        h = h.clamp(1e-10, (tf - tc).max(1e-10));
    }

    OdeSolution { t, y }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exponential(_: f64, y: f64) -> f64 {
        y
    }

    fn oscillator(t: f64, y: f64) -> f64 {
        -y + t.sin()
    }

    #[test]
    fn test_rk45_adaptive_exponential() {
        let sol = rk45_adaptive(exponential, 0.0, 1.0, 1.0, 1e-8, 0.1, 1e-6, 0.5);
        let exact = f64::exp(1.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 1e-6);
    }

    #[test]
    fn test_rk45_step_count() {
        let sol = rk45_adaptive(exponential, 0.0, 1.0, 1.0, 1e-6, 0.1, 1e-4, 0.5);
        // Adaptive should use fewer steps than fixed h=0.01
        assert!(sol.t.len() < 200, "Used {} steps", sol.t.len());
    }

    #[test]
    fn test_step_doubling_exponential() {
        let sol = step_doubling(exponential, 0.0, 1.0, 1.0, 1e-8, 0.1);
        let exact = f64::exp(1.0);
        assert!((sol.y.last().unwrap() - exact).abs() < 1e-6);
    }

    #[test]
    fn test_adaptive_oscillator() {
        let sol = rk45_adaptive(oscillator, 0.0, 0.0, 5.0, 1e-6, 0.1, 1e-4, 0.5);
        // Verify solution exists and has reasonable values
        assert!(sol.y.iter().all(|v| v.is_finite()));
        assert!(sol.t.len() > 10);
    }
}
