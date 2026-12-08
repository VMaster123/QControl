#pragma once

#include <functional>
#include <vector>

#include "qcontrol/classical/pendulum.hpp"
#include "qcontrol/classical/state.hpp"
#include "qcontrol/numerical/integrator.hpp"

namespace qcontrol::classical {

using numerical::Real;
using numerical::Vector2d;

/// Time-dependent scalar torque / disturbance callback.
using ScalarControlFunc = std::function<Real(Real t)>;

/// Diagnostics and trajectory record for the 1-DOF nonlinear pendulum.
struct PendulumTrajectoryStep {
  Real time = 0.0;
  PendulumState state;
  Real kinetic_energy = 0.0;
  Real potential_energy = 0.0;
  Real total_energy = 0.0;
};

struct PendulumTrajectory {
  std::vector<PendulumTrajectoryStep> steps;

  [[nodiscard]] const PendulumState& final_state() const {
    return steps.back().state;
  }
};

/// 1-DOF damped nonlinear pendulum ODE and energy utilities:
///   theta_dot = omega
///   omega_dot = (-m*g*l*sin(theta) - b*omega + u_c + d(t)) / J
class PendulumDynamics {
 public:
  explicit PendulumDynamics(PendulumParameters params = {});

  [[nodiscard]] const PendulumParameters& parameters() const noexcept {
    return params_;
  }
  void set_parameters(PendulumParameters params);

  /// Evaluates dx/dt = f(x, u_c, d) as a 2D vector [theta_dot, omega_dot]^T.
  [[nodiscard]] Vector2d rhs(
      const PendulumState& state,
      Real u_c = 0.0,
      Real disturbance = 0.0) const noexcept;

  /// Kinetic energy T = 0.5 * J * omega^2.
  [[nodiscard]] Real kinetic_energy(const PendulumState& state) const noexcept;

  /// Potential energy V = m * g * l * (1 - cos(theta)), zero at theta = 0.
  [[nodiscard]] Real potential_energy(const PendulumState& state) const noexcept;

  /// Total mechanical energy E = T + V.
  [[nodiscard]] Real total_energy(const PendulumState& state) const noexcept;

  /// Integrates from t0 to t1 with RK4 and records full trajectory with energies.
  [[nodiscard]] PendulumTrajectory simulate_trajectory(
      const PendulumState& x0,
      Real t0,
      Real t1,
      Real dt,
      const ScalarControlFunc& u_c_func = nullptr,
      const ScalarControlFunc& disturbance_func = nullptr) const;

 private:
  PendulumParameters params_;
};

}  // namespace qcontrol::classical
