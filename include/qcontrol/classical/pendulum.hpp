#pragma once

#include "qcontrol/numerical/linear_algebra.hpp"

namespace qcontrol::classical {

using numerical::Real;

/// Configurable physical parameters for the damped nonlinear pendulum.
/// Inertia J is independent of m and l; a simple point-mass rod would set J = m l^2.
/// Dynamics (ODEs) are not implemented in this milestone.
struct PendulumParameters {
  Real mass = 1.0;           // kg
  Real gravity = 9.81;       // m/s^2
  Real length = 1.0;         // m
  Real inertia = 1.0;        // kg m^2
  Real damping = 0.1;        // N m s / rad  (coefficient b)

  /// Throws std::invalid_argument if any parameter is non-physical.
  void validate() const;

  [[nodiscard]] bool is_valid() const noexcept;
};

}  // namespace qcontrol::classical
