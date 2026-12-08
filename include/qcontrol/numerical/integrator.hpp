#pragma once

#include <cmath>
#include <concepts>
#include <functional>
#include <vector>

#include "qcontrol/numerical/linear_algebra.hpp"

namespace qcontrol::numerical {

/// Point in a time-state trajectory.
template <typename State>
struct TrajectoryPoint {
  Real time = 0.0;
  State state;
};

/// Concept for state types supporting vector-space addition and real scalar multiplication.
template <typename T>
concept NumericalState = requires(T a, T b, Real s) {
  { a + b } -> std::convertible_to<T>;
  { s * a } -> std::convertible_to<T>;
  { a * s } -> std::convertible_to<T>;
};

/// Performs a single fourth-order Runge-Kutta (RK4) step:
///   k_1 = f(t, y)
///   k_2 = f(t + h/2, y + 0.5 * h * k_1)
///   k_3 = f(t + h/2, y + 0.5 * h * k_2)
///   k_4 = f(t + h,   y + h * k_3)
///   y_{n+1} = y + (h / 6) * (k_1 + 2 * k_2 + 2 * k_3 + k_4)
template <NumericalState State, typename RhsFunc>
State rk4_step(const RhsFunc& rhs, Real t, const State& y, Real dt) {
  const State k1 = rhs(t, y);
  const State k2 = rhs(t + 0.5 * dt, State(y + 0.5 * dt * k1));
  const State k3 = rhs(t + 0.5 * dt, State(y + 0.5 * dt * k2));
  const State k4 = rhs(t + dt, State(y + dt * k3));
  return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

/// Integrates ODE dy/dt = rhs(t, y) from t0 to t1 using fixed-step RK4 with step size dt.
/// Returns the final state y(t1).
template <NumericalState State, typename RhsFunc>
State rk4_integrate(
    const RhsFunc& rhs,
    Real t0,
    Real t1,
    const State& y0,
    Real dt) {
  if (dt <= 0.0) {
    throw std::invalid_argument("Integration step size dt must be strictly positive");
  }
  if (t1 <= t0) {
    return y0;
  }

  State current_y = y0;
  Real current_t = t0;

  while (current_t < t1) {
    const Real h = std::min(dt, t1 - current_t);
    current_y = rk4_step(rhs, current_t, current_y, h);
    current_t += h;
  }

  return current_y;
}

/// Integrates ODE dy/dt = rhs(t, y) and records trajectory at each step.
/// Optionally calls an observer callback: callback(t, y) at each step.
template <NumericalState State, typename RhsFunc, typename Observer = std::nullptr_t>
std::vector<TrajectoryPoint<State>> rk4_integrate_trajectory(
    const RhsFunc& rhs,
    Real t0,
    Real t1,
    const State& y0,
    Real dt,
    Observer observer = nullptr) {
  if (dt <= 0.0) {
    throw std::invalid_argument("Integration step size dt must be strictly positive");
  }

  std::vector<TrajectoryPoint<State>> trajectory;
  trajectory.push_back({t0, y0});

  if constexpr (!std::is_same_v<Observer, std::nullptr_t>) {
    observer(t0, y0);
  }

  if (t1 <= t0) {
    return trajectory;
  }

  State current_y = y0;
  Real current_t = t0;

  while (current_t < t1) {
    const Real h = std::min(dt, t1 - current_t);
    current_y = rk4_step(rhs, current_t, current_y, h);
    current_t += h;
    trajectory.push_back({current_t, current_y});

    if constexpr (!std::is_same_v<Observer, std::nullptr_t>) {
      observer(current_t, current_y);
    }
  }

  return trajectory;
}

}  // namespace qcontrol::numerical
