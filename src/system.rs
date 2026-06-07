//! ODE system solvers for vector-valued problems.

use crate::SystemSolution;

/// A function f(t, y) for a system of ODEs.
pub type SysFn = fn(f64, &[f64]) -> Vec<f64>;

/// RK4 solver for systems of ODEs.
pub fn rk4_system(f: SysFn, t0: f64, y0: &[f64], tf: f64, h: f64) -> SystemSolution {
    let n = y0.len();
    let mut t = vec![t0];
    let mut y = vec![y0.to_vec()];
    let mut tc = t0;
    let mut yc = y0.to_vec();

    while tc + h <= tf + 1e-12 {
        let k1 = f(tc, &yc);
        let mut y2 = vec![0.0; n];
        for i in 0..n {
            y2[i] = yc[i] + h * k1[i] / 2.0;
        }
        let k2 = f(tc + h / 2.0, &y2);
        let mut y3 = vec![0.0; n];
        for i in 0..n {
            y3[i] = yc[i] + h * k2[i] / 2.0;
        }
        let k3 = f(tc + h / 2.0, &y3);
        let mut y4 = vec![0.0; n];
        for i in 0..n {
            y4[i] = yc[i] + h * k3[i];
        }
        let k4 = f(tc + h, &y4);

        for i in 0..n {
            yc[i] += h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        }
        tc += h;
        t.push(tc);
        y.push(yc.clone());
    }

    SystemSolution { t, y }
}

/// Forward Euler solver for systems.
pub fn euler_system(f: SysFn, t0: f64, y0: &[f64], tf: f64, h: f64) -> SystemSolution {
    let n = y0.len();
    let mut t = vec![t0];
    let mut y = vec![y0.to_vec()];
    let mut tc = t0;
    let mut yc = y0.to_vec();

    while tc + h <= tf + 1e-12 {
        let rhs = f(tc, &yc);
        for i in 0..n {
            yc[i] += h * rhs[i];
        }
        tc += h;
        t.push(tc);
        y.push(yc.clone());
    }

    SystemSolution { t, y }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Harmonic oscillator: y'' + y = 0 => y1' = y2, y2' = -y1
    fn harmonic(_: f64, y: &[f64]) -> Vec<f64> {
        vec![y[1], -y[0]]
    }

    /// Lotka-Volterra predator-prey
    fn lotka_volterra(_: f64, y: &[f64]) -> Vec<f64> {
        let a = 1.5;
        let b = 1.0;
        let c = 1.0;
        let d = 1.5;
        vec![a * y[0] - b * y[0] * y[1], -c * y[1] + d * y[0] * y[1]]
    }

    #[test]
    fn test_rk4_harmonic_oscillator() {
        // y(0)=[1,0] => y(t) = [cos(t), -sin(t)]
        let sol = rk4_system(harmonic, 0.0, &[1.0, 0.0], 1.0, 0.01);
        let y_final = sol.y.last().unwrap();
        assert!((y_final[0] - 1.0_f64.cos()).abs() < 1e-6);
        assert!((y_final[1] - (-1.0_f64.sin())).abs() < 1e-6);
    }

    #[test]
    fn test_rk4_harmonic_period() {
        let sol = rk4_system(harmonic, 0.0, &[1.0, 0.0], 2.0 * std::f64::consts::PI, 0.001);
        let y_final = sol.y.last().unwrap();
        // After one full period, should return to [1, 0]
        assert!((y_final[0] - 1.0).abs() < 1e-3);
        assert!((y_final[1]).abs() < 1e-3);
    }

    #[test]
    fn test_euler_system_harmonic() {
        let sol = euler_system(harmonic, 0.0, &[1.0, 0.0], 1.0, 0.001);
        let y_final = sol.y.last().unwrap();
        assert!((y_final[0] - 1.0_f64.cos()).abs() < 0.01);
    }

    #[test]
    fn test_lotka_volterra_positivity() {
        let sol = rk4_system(lotka_volterra, 0.0, &[2.0, 1.0], 10.0, 0.001);
        // Populations should stay positive
        for yi in &sol.y {
            assert!(yi[0] > 0.0 && yi[1] > 0.0);
        }
    }

    #[test]
    fn test_3d_system() {
        // Lorenz-like: y' = [y1, y2, y3] => trivial linear
        fn linear3d(_: f64, y: &[f64]) -> Vec<f64> {
            vec![-y[0], -2.0 * y[1], -3.0 * y[2]]
        }
        let sol = rk4_system(linear3d, 0.0, &[1.0, 1.0, 1.0], 1.0, 0.01);
        let yf = sol.y.last().unwrap();
        assert!((yf[0] - f64::exp(-1.0)).abs() < 1e-5);
        assert!((yf[1] - f64::exp(-2.0)).abs() < 1e-5);
        assert!((yf[2] - f64::exp(-3.0)).abs() < 1e-5);
    }
}
