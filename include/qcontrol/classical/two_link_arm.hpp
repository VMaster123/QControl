#pragma once

#include <functional>
#include <vector>

#include "qcontrol/numerical/linear_algebra.hpp"

namespace qcontrol::classical {

using numerical::Real;
using numerical::Vector2d;
using Vector4d = Eigen::Vector4d;
using Matrix2d = Eigen::Matrix2d;

/// Physical parameters for a 2-link planar revolute robotic arm with optional
/// end-effector payload mass m_payload >= 0.
/// Coordinates:
///   q1: shoulder angle from downward vertical (rad), counter-clockwise positive
///   q2: elbow relative angle from link 1 extension (rad)
struct TwoLinkArmParameters {
  Real mass1 = 0.8;        // Link 1 mass (kg)
  Real mass2 = 0.6;        // Link 2 mass (kg)
  Real length1 = 0.5;      // Link 1 length L1 (m)
  Real length2 = 0.4;      // Link 2 length L2 (m)
  Real com1 = 0.25;        // Link 1 CoM distance l_c1 from joint 1 (m)
  Real com2 = 0.20;        // Link 2 CoM distance l_c2 from joint 2 (m)
  Real inertia1 = 0.15;    // Link 1 + actuator reflected inertia I1 (kg*m^2)
  Real inertia2 = 0.08;    // Link 2 + actuator reflected inertia I2 (kg*m^2)
  Real damping1 = 0.60;    // Joint 1 viscous damping b1 (N*m*s/rad)
  Real damping2 = 0.30;    // Joint 2 viscous damping b2 (N*m*s/rad)
  Real gravity = 9.81;     // Gravitational acceleration g (m/s^2)

  [[nodiscard]] bool is_valid() const noexcept;
  void validate() const;
};

/// State of the 2-joint planar robotic arm: [q1, q2, dq1, dq2]^T.
struct TwoLinkArmState {
  Real q1 = 0.0;
  Real q2 = 0.0;
  Real dq1 = 0.0;
  Real dq2 = 0.0;

  [[nodiscard]] Vector2d positions() const {
    Vector2d q;
    q << q1, q2;
    return q;
  }

  [[nodiscard]] Vector2d velocities() const {
    Vector2d dq;
    dq << dq1, dq2;
    return dq;
  }

  [[nodiscard]] Vector4d vector() const {
    Vector4d x;
    x << q1, q2, dq1, dq2;
    return x;
  }

  static TwoLinkArmState from_vector(const Vector4d& x) {
    return TwoLinkArmState{x(0), x(1), x(2), x(3)};
  }

  [[nodiscard]] static TwoLinkArmState downward_rest() {
    return TwoLinkArmState{0.0, 0.0, 0.0, 0.0};
  }
};

using TwoLinkTorqueFunc = std::function<Vector2d(Real t)>;
using PayloadMassFunc = std::function<Real(Real t)>;

struct TwoLinkTrajectoryStep {
  Real time = 0.0;
  TwoLinkArmState state;
  Real payload_mass = 0.0;
  Real kinetic_energy = 0.0;
  Real potential_energy = 0.0;
  Real total_energy = 0.0;
};

struct TwoLinkTrajectory {
  std::vector<TwoLinkTrajectoryStep> steps;

  [[nodiscard]] const TwoLinkArmState& final_state() const {
    return steps.back().state;
  }
};

/// Euler-Lagrange dynamics for a 2-link planar revolute robotic arm carrying an
/// end-effector point-mass payload m_p >= 0:
///   M(q; m_p) q_ddot + C(q, q_dot; m_p) q_dot + B q_dot + g(q; m_p) = tau + d(t)
class TwoLinkArmDynamics {
 public:
  explicit TwoLinkArmDynamics(TwoLinkArmParameters params = {});

  [[nodiscard]] const TwoLinkArmParameters& parameters() const noexcept {
    return params_;
  }
  void set_parameters(TwoLinkArmParameters params);

  /// Symmetric positive-definite 2x2 manipulator inertia matrix M(q; payload_mass).
  [[nodiscard]] Matrix2d inertia_matrix(
      const Vector2d& q,
      Real payload_mass = 0.0) const;

  /// Coriolis / centrifugal matrix C(q, dq; payload_mass) satisfying dM/dt - 2C skew-symmetric.
  [[nodiscard]] Matrix2d coriolis_matrix(
      const Vector2d& q,
      const Vector2d& dq,
      Real payload_mass = 0.0) const;

  /// Gravity torque vector g(q; payload_mass) = dV/dq.
  [[nodiscard]] Vector2d gravity_vector(
      const Vector2d& q,
      Real payload_mass = 0.0) const;

  /// End-effector Cartesian position (x, y) where (0, 0) is shoulder and -y is downward.
  [[nodiscard]] Vector2d end_effector_position(const Vector2d& q) const noexcept;

  /// Kinetic energy T = 0.5 * dq^T M(q; payload_mass) dq.
  [[nodiscard]] Real kinetic_energy(
      const TwoLinkArmState& state,
      Real payload_mass = 0.0) const;

  /// Potential energy V(q; payload_mass), zero at downward equilibrium (q1=0, q2=0).
  [[nodiscard]] Real potential_energy(
      const TwoLinkArmState& state,
      Real payload_mass = 0.0) const;

  /// Total mechanical energy E = T + V.
  [[nodiscard]] Real total_energy(
      const TwoLinkArmState& state,
      Real payload_mass = 0.0) const;

  /// Evaluates 4D state derivative [dq1, dq2, ddq1, ddq2]^T.
  [[nodiscard]] Vector4d rhs(
      const TwoLinkArmState& state,
      const Vector2d& tau = Vector2d::Zero(),
      Real payload_mass = 0.0,
      const Vector2d& disturbance = Vector2d::Zero()) const;

  /// Integrates 2-link dynamics with RK4 for constant or time-varying payload mass.
  [[nodiscard]] TwoLinkTrajectory simulate_trajectory(
      const TwoLinkArmState& x0,
      Real t0,
      Real t1,
      Real dt,
      const TwoLinkTorqueFunc& tau_func = nullptr,
      const PayloadMassFunc& payload_func = nullptr,
      const TwoLinkTorqueFunc& disturbance_func = nullptr) const;

 private:
  TwoLinkArmParameters params_;
};

}  // namespace qcontrol::classical
