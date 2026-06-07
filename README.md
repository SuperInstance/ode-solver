# ode-solver

Research-grade ordinary differential equation solvers in pure Rust.

## Features

- **Euler methods**: Forward, improved (Heun's), backward (implicit)
- **Runge-Kutta**: Classical RK4 with convergence order verification
- **Adams-Bashforth**: Multistep methods of orders 1–4
- **Adaptive step-size**: Dormand-Prince RK4(5) and step-doubling
- **System solvers**: Vector-valued ODEs (harmonic oscillator, Lotka-Volterra, etc.)

## Usage

```rust
use ode_solver::rk4::rk4;

fn main() {
    // Solve y' = y, y(0) = 1 on [0, 1]
    let sol = rk4(|_t, y| y, 0.0, 1.0, 1.0, 0.01);
    println!("y(1) = {:.10}, exact = {:.10}", sol.y.last().unwrap(), std::f64::consts::E);
}
```

## No Dependencies

This crate uses only `std` — no external crates required.

## License

MIT OR Apache-2.0
