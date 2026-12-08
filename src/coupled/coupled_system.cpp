#include "qcontrol/coupled/coupled_system.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "qcontrol/numerical/integrator.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace qcontrol::coupled {
namespace {

Eigen::Vector3d extract_bloch(const Matrix2cd& rho) noexcept {
  const Real x = (quantum::sigma_x() * rho).trace().real();
  const Real y = (quantum::sigma_y() * rho).trace().real();
  const Real z = (quantum::sigma_z() * rho).trace().real();
  return Eigen::Vector3d{x, y, z};
}

Real extract_z(const Matrix2cd& rho) noexcept {
  // Tr(sigma_z * rho) = rho(0,0) - rho(1,1)
  return rho(0, 0).real() - rho(1, 1).real();
}

struct CoupledVec1D {
  Matrix2cd rho = Matrix2cd::Zero();
  Vector2d mech = Vector2d::Zero();

  CoupledVec1D operator+(const CoupledVec1D& other) const {
    return CoupledVec1D{rho + other.rho, mech + other.mech};
  }
  CoupledVec1D operator*(Real s) const {
    return CoupledVec1D{rho * s, mech * s};
  }
};

inline CoupledVec1D operator*(Real s, const CoupledVec1D& v) {
  return v * s;
}

struct CoupledVec2D {
  Matrix2cd rho1 = Matrix2cd::Zero();
  Matrix2cd rho2 = Matrix2cd::Zero();
  classical::Vector4d arm = classical::Vector4d::Zero();

  CoupledVec2D operator+(const CoupledVec2D& other) const {
    return CoupledVec2D{rho1 + other.rho1, rho2 + other.rho2, arm + other.arm};
  }
  CoupledVec2D operator*(Real s) const {
    return CoupledVec2D{rho1 * s, rho2 * s, arm * s};
  }
};

inline CoupledVec2D operator*(Real s, const CoupledVec2D& v) {
  return v * s;
}

void update_diag(
    QuantumTrajectoryDiagnostics& diag,
    const PhysicalityReport& rep) noexcept {
  diag.max_hermiticity_error = std::max(diag.max_hermiticity_error, rep.hermiticity_error);
  diag.max_trace_error = std::max(diag.max_trace_error, rep.trace_error);
  diag.min_eigenvalue = std::min(diag.min_eigenvalue, rep.min_eigenvalue);
  if (!rep.is_physical()) {
    diag.all_steps_physical = false;
    diag.violations_count++;
  }
  diag.step_count++;
}

}  // namespace

// ============================================================================
// CoupledSystem1D
// ============================================================================

Eigen::Vector3d CoupledState1D::bloch_vector() const noexcept {
  return extract_bloch(rho.matrix());
}

CoupledSystem1D::CoupledSystem1D(
    HamiltonianParameters h_params,
    DecoherenceRates rates,
    PendulumParameters pendulum_params,
    Real transduction_eta,
    PhysicalityTolerances tolerances)
    : q_sim_(std::move(h_params), std::move(rates), tolerances),
      pendulum_(std::move(pendulum_params)),
      eta_(transduction_eta) {
  if (!std::isfinite(eta_)) {
    throw std::invalid_argument("Transduction coefficient eta must be finite");
  }
}

Real CoupledSystem1D::quantum_torque(const DensityMatrix2& rho) const noexcept {
  return eta_ * extract_z(rho.matrix());
}

CoupledTrajectory1D CoupledSystem1D::simulate_trajectory(
    const CoupledState1D& initial_state,
    Real t0,
    Real t1,
    Real dt,
    const CoupledPolicy1D& policy,
    const classical::ScalarControlFunc& disturbance_func) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("Integration step size dt must be strictly positive");
  }

  CoupledTrajectory1D traj;
  traj.diagnostics.min_eigenvalue = 1.0;

  auto record = [&](Real t, const CoupledState1D& st) {
    const QuantumControl u = policy ? policy(t, st) : QuantumControl{};
    const Real tau_q = quantum_torque(st.rho);
    const Real delta = quantum::compute_detuning(q_sim_.hamiltonian_parameters(), st.mechanical.theta);
    const Real purity = st.rho.purity();
    const PhysicalityReport rep = st.rho.physicality(q_sim_.tolerances());

    update_diag(traj.diagnostics, rep);
    traj.min_purity = std::min(traj.min_purity, purity);

    traj.steps.push_back(CoupledStep1D{
        t, st, u, tau_q, delta, purity, rep});
  };

  record(t0, initial_state);
  if (t1 <= t0) {
    return traj;
  }

  auto rhs = [&](Real t, const CoupledVec1D& y) -> CoupledVec1D {
    const CoupledState1D st{DensityMatrix2{y.rho}, PendulumState::from_vector(y.mech)};
    const QuantumControl u = policy ? policy(t, st) : QuantumControl{};
    const Real dist = disturbance_func ? disturbance_func(t) : 0.0;

    const Matrix2cd d_rho = q_sim_.compute_rhs(y.rho, u, st.mechanical.theta);
    const Real tau_q = eta_ * extract_z(y.rho);
    const Vector2d d_mech = pendulum_.rhs(st.mechanical, tau_q, dist);
    return CoupledVec1D{d_rho, d_mech};
  };

  CoupledVec1D y{initial_state.rho.matrix(), initial_state.mechanical.vector()};
  Real t = t0;
  while (t < t1) {
    const Real h = std::min(dt, t1 - t);
    y = numerical::rk4_step(rhs, t, y, h);
    t += h;
    record(t, CoupledState1D{DensityMatrix2{y.rho}, PendulumState::from_vector(y.mech)});
  }

  return traj;
}

Real CoupledSystem1D::evaluate_cost(
    const CoupledTrajectory1D& traj,
    const std::function<Real(Real t)>& q_ref_func,
    const OptimalControlWeights& weights) {
  if (traj.steps.size() < 2) {
    return 0.0;
  }

  auto integrand = [&](const CoupledStep1D& s) -> Real {
    const Real q_star = q_ref_func ? q_ref_func(s.time) : 0.0;
    const Real track_err = s.state.mechanical.theta - q_star;
    const Real ctrl_sq = s.control.omega_x * s.control.omega_x +
                         s.control.omega_y * s.control.omega_y;
    const Real purity_pen = Real{1.0} - s.purity;
    return track_err * track_err +
           weights.lambda_control * ctrl_sq +
           weights.lambda_purity * purity_pen;
  };

  Real total = 0.0;
  for (size_t i = 0; i + 1 < traj.steps.size(); ++i) {
    const Real dt_step = traj.steps[i + 1].time - traj.steps[i].time;
    total += Real{0.5} * (integrand(traj.steps[i]) + integrand(traj.steps[i + 1])) * dt_step;
  }
  return total;
}

// ============================================================================
// CoupledTwoLinkSystem
// ============================================================================

Eigen::Vector3d CoupledState2D::bloch_vector(size_t joint_idx) const {
  if (joint_idx >= 2) {
    throw std::out_of_range("Joint index must be 0 or 1");
  }
  return extract_bloch(rho[joint_idx].matrix());
}

CoupledTwoLinkSystem::CoupledTwoLinkSystem(
    std::array<HamiltonianParameters, 2> h_params,
    std::array<DecoherenceRates, 2> rates,
    TwoLinkArmParameters arm_params,
    Vector2d transduction_eta,
    PhysicalityTolerances tolerances)
    : h_params_(std::move(h_params)),
      rates_(std::move(rates)),
      q_sims_{
          QuantumSimulator(h_params_[0], rates_[0], tolerances),
          QuantumSimulator(h_params_[1], rates_[1], tolerances)},
      arm_(std::move(arm_params)),
      eta_(std::move(transduction_eta)) {
  if (!std::isfinite(eta_(0)) || !std::isfinite(eta_(1))) {
    throw std::invalid_argument("Transduction coefficients eta must be finite");
  }
}

Vector2d CoupledTwoLinkSystem::quantum_torques(
    const std::array<DensityMatrix2, 2>& rhos) const noexcept {
  Vector2d tau;
  tau(0) = eta_(0) * extract_z(rhos[0].matrix());
  tau(1) = eta_(1) * extract_z(rhos[1].matrix());
  return tau;
}

CoupledTrajectory2D CoupledTwoLinkSystem::simulate_trajectory(
    const CoupledState2D& initial_state,
    Real t0,
    Real t1,
    Real dt,
    const CoupledPolicy2D& policy,
    const PayloadMassFunc& payload_func,
    const classical::TwoLinkTorqueFunc& disturbance_func) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("Integration step size dt must be strictly positive");
  }

  CoupledTrajectory2D traj;
  traj.diagnostics[0].min_eigenvalue = 1.0;
  traj.diagnostics[1].min_eigenvalue = 1.0;

  auto record = [&](Real t, const CoupledState2D& st) {
    const TwoLinkQuantumControls ctrls = policy ? policy(t, st) : TwoLinkQuantumControls{};
    const Vector2d tau_q = quantum_torques(st.rho);
    Vector2d det;
    det(0) = quantum::compute_detuning(h_params_[0], st.arm.q1);
    det(1) = quantum::compute_detuning(h_params_[1], st.arm.q2);
    const Real mp = payload_func ? payload_func(t) : 0.0;

    const std::array<Real, 2> purities = {st.rho[0].purity(), st.rho[1].purity()};
    const std::array<PhysicalityReport, 2> reps = {
        st.rho[0].physicality(q_sims_[0].tolerances()),
        st.rho[1].physicality(q_sims_[1].tolerances())};

    update_diag(traj.diagnostics[0], reps[0]);
    update_diag(traj.diagnostics[1], reps[1]);
    traj.min_purity = std::min({traj.min_purity, purities[0], purities[1]});
    if (!reps[0].is_physical() || !reps[1].is_physical()) {
      traj.all_steps_physical = false;
    }

    traj.steps.push_back(CoupledStep2D{
        t, st, ctrls, tau_q, det, mp, purities, reps});
  };

  record(t0, initial_state);
  if (t1 <= t0) {
    return traj;
  }

  auto rhs = [&](Real t, const CoupledVec2D& y) -> CoupledVec2D {
    const CoupledState2D st{
        {DensityMatrix2{y.rho1}, DensityMatrix2{y.rho2}},
        TwoLinkArmState::from_vector(y.arm)};
    const TwoLinkQuantumControls ctrls = policy ? policy(t, st) : TwoLinkQuantumControls{};
    const Real mp = payload_func ? payload_func(t) : 0.0;
    const Vector2d dist = disturbance_func ? disturbance_func(t) : Vector2d::Zero();

    const Matrix2cd d_rho1 = q_sims_[0].compute_rhs(y.rho1, ctrls.joint1, st.arm.q1);
    const Matrix2cd d_rho2 = q_sims_[1].compute_rhs(y.rho2, ctrls.joint2, st.arm.q2);

    Vector2d tau_q;
    tau_q(0) = eta_(0) * extract_z(y.rho1);
    tau_q(1) = eta_(1) * extract_z(y.rho2);
    const classical::Vector4d d_arm = arm_.rhs(st.arm, tau_q, mp, dist);

    return CoupledVec2D{d_rho1, d_rho2, d_arm};
  };

  CoupledVec2D y{
      initial_state.rho[0].matrix(),
      initial_state.rho[1].matrix(),
      initial_state.arm.vector()};
  Real t = t0;
  while (t < t1) {
    const Real h = std::min(dt, t1 - t);
    y = numerical::rk4_step(rhs, t, y, h);
    t += h;
    record(t, CoupledState2D{
        {DensityMatrix2{y.rho1}, DensityMatrix2{y.rho2}},
        TwoLinkArmState::from_vector(y.arm)});
  }

  return traj;
}

Real CoupledTwoLinkSystem::evaluate_cost(
    const CoupledTrajectory2D& traj,
    const std::function<Vector2d(Real t)>& q_ref_func,
    const std::function<Vector2d(Real t)>& dq_ref_func,
    const OptimalControlWeights& weights) {
  if (traj.steps.size() < 2) {
    return 0.0;
  }

  auto integrand = [&](const CoupledStep2D& s) -> Real {
    const Vector2d q_star = q_ref_func ? q_ref_func(s.time) : Vector2d::Zero();
    const Vector2d q_err = s.state.arm.positions() - q_star;
    Real val = q_err.squaredNorm();

    if (weights.lambda_velocity > 0.0 && dq_ref_func) {
      const Vector2d dq_err = s.state.arm.velocities() - dq_ref_func(s.time);
      val += weights.lambda_velocity * dq_err.squaredNorm();
    }

    const Real u_sq =
        s.controls.joint1.omega_x * s.controls.joint1.omega_x +
        s.controls.joint1.omega_y * s.controls.joint1.omega_y +
        s.controls.joint2.omega_x * s.controls.joint2.omega_x +
        s.controls.joint2.omega_y * s.controls.joint2.omega_y;
    const Real purity_pen = (Real{1.0} - s.purities[0]) + (Real{1.0} - s.purities[1]);

    return val + weights.lambda_control * u_sq + weights.lambda_purity * purity_pen;
  };

  Real total = 0.0;
  for (size_t i = 0; i + 1 < traj.steps.size(); ++i) {
    const Real dt_step = traj.steps[i + 1].time - traj.steps[i].time;
    total += Real{0.5} * (integrand(traj.steps[i]) + integrand(traj.steps[i + 1])) * dt_step;
  }
  return total;
}

}  // namespace qcontrol::coupled
