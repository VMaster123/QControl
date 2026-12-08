#include "qcontrol/classical/dynamics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qcontrol::classical {

PendulumDynamics::PendulumDynamics(PendulumParameters params)
    : params_(std::move(params)) {
  params_.validate();
}

void PendulumDynamics::set_parameters(PendulumParameters params) {
  params.validate();
  params_ = std::move(params);
}

Vector2d PendulumDynamics::rhs(
    const PendulumState& state,
    Real u_c,
    Real disturbance) const noexcept {
  const Real grav_torque = params_.mass * params_.gravity * params_.length * std::sin(state.theta);
  const Real damp_torque = params_.damping * state.omega;
  const Real omega_dot = (-grav_torque - damp_torque + u_c + disturbance) / params_.inertia;
  Vector2d dx;
  dx << state.omega, omega_dot;
  return dx;
}

Real PendulumDynamics::kinetic_energy(const PendulumState& state) const noexcept {
  return Real{0.5} * params_.inertia * state.omega * state.omega;
}

Real PendulumDynamics::potential_energy(const PendulumState& state) const noexcept {
  return params_.mass * params_.gravity * params_.length * (Real{1.0} - std::cos(state.theta));
}

Real PendulumDynamics::total_energy(const PendulumState& state) const noexcept {
  return kinetic_energy(state) + potential_energy(state);
}

PendulumTrajectory PendulumDynamics::simulate_trajectory(
    const PendulumState& x0,
    Real t0,
    Real t1,
    Real dt,
    const ScalarControlFunc& u_c_func,
    const ScalarControlFunc& disturbance_func) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("Integration step size dt must be strictly positive");
  }

  PendulumTrajectory traj;
  auto record = [&](Real t, const PendulumState& st) {
    const Real ke = kinetic_energy(st);
    const Real pe = potential_energy(st);
    traj.steps.push_back(PendulumTrajectoryStep{t, st, ke, pe, ke + pe});
  };

  record(t0, x0);
  if (t1 <= t0) {
    return traj;
  }

  auto ode_rhs = [&](Real t, const Vector2d& y) -> Vector2d {
    const Real u = u_c_func ? u_c_func(t) : 0.0;
    const Real d = disturbance_func ? disturbance_func(t) : 0.0;
    return rhs(PendulumState::from_vector(y), u, d);
  };

  Vector2d y = x0.vector();
  Real t = t0;
  while (t < t1) {
    const Real h = std::min(dt, t1 - t);
    y = numerical::rk4_step(ode_rhs, t, y, h);
    t += h;
    record(t, PendulumState::from_vector(y));
  }

  return traj;
}

}  // namespace qcontrol::classical
