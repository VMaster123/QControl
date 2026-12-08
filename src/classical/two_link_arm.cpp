#include "qcontrol/classical/two_link_arm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "qcontrol/numerical/integrator.hpp"

namespace qcontrol::classical {
namespace {

bool is_pos_finite(Real x) noexcept {
  return std::isfinite(x) && x > 0.0;
}

bool is_nonneg_finite(Real x) noexcept {
  return std::isfinite(x) && x >= 0.0;
}

void validate_payload(Real payload_mass) {
  if (!is_nonneg_finite(payload_mass)) {
    throw std::invalid_argument("Payload mass must be finite and >= 0");
  }
}

}  // namespace

bool TwoLinkArmParameters::is_valid() const noexcept {
  return is_pos_finite(mass1) && is_pos_finite(mass2) &&
         is_pos_finite(length1) && is_pos_finite(length2) &&
         is_nonneg_finite(com1) && com1 <= length1 &&
         is_nonneg_finite(com2) && com2 <= length2 &&
         is_pos_finite(inertia1) && is_pos_finite(inertia2) &&
         is_nonneg_finite(damping1) && is_nonneg_finite(damping2) &&
         is_pos_finite(gravity);
}

void TwoLinkArmParameters::validate() const {
  if (!is_pos_finite(mass1) || !is_pos_finite(mass2)) {
    throw std::invalid_argument("Link masses must be finite and > 0");
  }
  if (!is_pos_finite(length1) || !is_pos_finite(length2)) {
    throw std::invalid_argument("Link lengths must be finite and > 0");
  }
  if (!is_nonneg_finite(com1) || com1 > length1 ||
      !is_nonneg_finite(com2) || com2 > length2) {
    throw std::invalid_argument("Link CoM distances must lie in [0, length]");
  }
  if (!is_pos_finite(inertia1) || !is_pos_finite(inertia2)) {
    throw std::invalid_argument("Link inertias must be finite and > 0");
  }
  if (!is_nonneg_finite(damping1) || !is_nonneg_finite(damping2)) {
    throw std::invalid_argument("Joint damping coefficients must be finite and >= 0");
  }
  if (!is_pos_finite(gravity)) {
    throw std::invalid_argument("Gravity must be finite and > 0");
  }
}

TwoLinkArmDynamics::TwoLinkArmDynamics(TwoLinkArmParameters params)
    : params_(std::move(params)) {
  params_.validate();
}

void TwoLinkArmDynamics::set_parameters(TwoLinkArmParameters params) {
  params.validate();
  params_ = std::move(params);
}

Matrix2d TwoLinkArmDynamics::inertia_matrix(
    const Vector2d& q,
    Real payload_mass) const {
  validate_payload(payload_mass);

  const Real m2_eff = params_.mass2 + payload_mass;
  const Real L1 = params_.length1;
  const Real L2 = params_.length2;

  const Real delta = params_.inertia2 + params_.mass2 * params_.com2 * params_.com2 +
                     payload_mass * L2 * L2;
  const Real alpha = params_.inertia1 + params_.mass1 * params_.com1 * params_.com1 +
                     m2_eff * L1 * L1 + delta;
  const Real beta = L1 * (params_.mass2 * params_.com2 + payload_mass * L2);
  const Real c2 = std::cos(q(1));

  Matrix2d M;
  M(0, 0) = alpha + Real{2.0} * beta * c2;
  M(0, 1) = delta + beta * c2;
  M(1, 0) = M(0, 1);
  M(1, 1) = delta;
  return M;
}

Matrix2d TwoLinkArmDynamics::coriolis_matrix(
    const Vector2d& q,
    const Vector2d& dq,
    Real payload_mass) const {
  validate_payload(payload_mass);

  const Real beta = params_.length1 * (params_.mass2 * params_.com2 + payload_mass * params_.length2);
  const Real h = -beta * std::sin(q(1));

  Matrix2d C;
  C(0, 0) = h * dq(1);
  C(0, 1) = h * (dq(0) + dq(1));
  C(1, 0) = -h * dq(0);
  C(1, 1) = 0.0;
  return C;
}

Vector2d TwoLinkArmDynamics::gravity_vector(
    const Vector2d& q,
    Real payload_mass) const {
  validate_payload(payload_mass);

  const Real m2_eff = params_.mass2 + payload_mass;
  const Real k1 = (params_.mass1 * params_.com1 + m2_eff * params_.length1) * params_.gravity;
  const Real k2 = (params_.mass2 * params_.com2 + payload_mass * params_.length2) * params_.gravity;

  Vector2d g;
  const Real s1 = std::sin(q(0));
  const Real s12 = std::sin(q(0) + q(1));
  g(0) = k1 * s1 + k2 * s12;
  g(1) = k2 * s12;
  return g;
}

Vector2d TwoLinkArmDynamics::end_effector_position(const Vector2d& q) const noexcept {
  const Real q12 = q(0) + q(1);
  Vector2d pos;
  pos(0) = params_.length1 * std::sin(q(0)) + params_.length2 * std::sin(q12);
  pos(1) = -(params_.length1 * std::cos(q(0)) + params_.length2 * std::cos(q12));
  return pos;
}

Real TwoLinkArmDynamics::kinetic_energy(
    const TwoLinkArmState& state,
    Real payload_mass) const {
  const Vector2d q = state.positions();
  const Vector2d dq = state.velocities();
  const Matrix2d M = inertia_matrix(q, payload_mass);
  return Real{0.5} * dq.dot(M * dq);
}

Real TwoLinkArmDynamics::potential_energy(
    const TwoLinkArmState& state,
    Real payload_mass) const {
  validate_payload(payload_mass);

  const Real m2_eff = params_.mass2 + payload_mass;
  const Real k1 = (params_.mass1 * params_.com1 + m2_eff * params_.length1) * params_.gravity;
  const Real k2 = (params_.mass2 * params_.com2 + payload_mass * params_.length2) * params_.gravity;

  return k1 * (Real{1.0} - std::cos(state.q1)) +
         k2 * (Real{1.0} - std::cos(state.q1 + state.q2));
}

Real TwoLinkArmDynamics::total_energy(
    const TwoLinkArmState& state,
    Real payload_mass) const {
  return kinetic_energy(state, payload_mass) + potential_energy(state, payload_mass);
}

Vector4d TwoLinkArmDynamics::rhs(
    const TwoLinkArmState& state,
    const Vector2d& tau,
    Real payload_mass,
    const Vector2d& disturbance) const {
  const Vector2d q = state.positions();
  const Vector2d dq = state.velocities();

  const Matrix2d M = inertia_matrix(q, payload_mass);
  const Matrix2d C = coriolis_matrix(q, dq, payload_mass);
  const Vector2d g_vec = gravity_vector(q, payload_mass);

  Vector2d damping_torque;
  damping_torque << params_.damping1 * dq(0), params_.damping2 * dq(1);

  const Vector2d rhs_torque = tau + disturbance - C * dq - damping_torque - g_vec;
  // Exact closed-form 2x2 solve (M is strictly SPD)
  const Real det = M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0);
  Vector2d ddq;
  ddq(0) = (M(1, 1) * rhs_torque(0) - M(0, 1) * rhs_torque(1)) / det;
  ddq(1) = (-M(1, 0) * rhs_torque(0) + M(0, 0) * rhs_torque(1)) / det;

  Vector4d dx;
  dx << dq(0), dq(1), ddq(0), ddq(1);
  return dx;
}

TwoLinkTrajectory TwoLinkArmDynamics::simulate_trajectory(
    const TwoLinkArmState& x0,
    Real t0,
    Real t1,
    Real dt,
    const TwoLinkTorqueFunc& tau_func,
    const PayloadMassFunc& payload_func,
    const TwoLinkTorqueFunc& disturbance_func) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("Integration step size dt must be strictly positive");
  }

  TwoLinkTrajectory traj;
  auto record = [&](Real t, const TwoLinkArmState& st) {
    const Real mp = payload_func ? payload_func(t) : 0.0;
    const Real ke = kinetic_energy(st, mp);
    const Real pe = potential_energy(st, mp);
    traj.steps.push_back(TwoLinkTrajectoryStep{t, st, mp, ke, pe, ke + pe});
  };

  record(t0, x0);
  if (t1 <= t0) {
    return traj;
  }

  auto ode_rhs = [&](Real t, const Vector4d& y) -> Vector4d {
    const Vector2d tau = tau_func ? tau_func(t) : Vector2d::Zero();
    const Real mp = payload_func ? payload_func(t) : 0.0;
    const Vector2d dist = disturbance_func ? disturbance_func(t) : Vector2d::Zero();
    return rhs(TwoLinkArmState::from_vector(y), tau, mp, dist);
  };

  Vector4d y = x0.vector();
  Real t = t0;
  while (t < t1) {
    const Real h = std::min(dt, t1 - t);
    y = numerical::rk4_step(ode_rhs, t, y, h);
    t += h;
    record(t, TwoLinkArmState::from_vector(y));
  }

  return traj;
}

}  // namespace qcontrol::classical
