#pragma once

#include <array>
#include <functional>
#include <vector>

#include "qcontrol/classical/dynamics.hpp"
#include "qcontrol/classical/two_link_arm.hpp"
#include "qcontrol/numerical/validation.hpp"
#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/fidelity.hpp"
#include "qcontrol/quantum/hamiltonian.hpp"
#include "qcontrol/quantum/lindblad.hpp"
#include "qcontrol/quantum/measurement.hpp"
#include "qcontrol/quantum/propagator.hpp"

namespace qcontrol::coupled {

using classical::PayloadMassFunc;
using classical::PendulumDynamics;
using classical::PendulumParameters;
using classical::PendulumState;
using classical::TwoLinkArmDynamics;
using classical::TwoLinkArmParameters;
using classical::TwoLinkArmState;
using numerical::Matrix2cd;
using numerical::PhysicalityTolerances;
using numerical::Real;
using numerical::Vector2d;
using quantum::DecoherenceRates;
using quantum::DensityMatrix2;
using quantum::HamiltonianParameters;
using quantum::PhysicalityReport;
using quantum::QuantumControl;
using quantum::QuantumSimulator;
using quantum::QuantumTrajectoryDiagnostics;

/// Objective functional weights from Eq. (24):
///   J = int_0^T [ ||q - q*||^2 + lambda_v * ||dq - dq*||^2
///                 + lambda_1 * sum_j (Omega_xj^2 + Omega_yj^2)
///                 + lambda_2 * sum_j (1 - Tr(rho_j^2)) ] dt
struct OptimalControlWeights {
  Real lambda_velocity = 0.0;
  Real lambda_control = 1e-3;  // lambda_1
  Real lambda_purity = 1e-2;   // lambda_2
};

// ============================================================================
// 1-DOF Coupled Quantum-Classical System (5D State Space, Paper Eq. (22))
// ============================================================================

struct CoupledState1D {
  DensityMatrix2 rho = DensityMatrix2::ground();
  PendulumState mechanical = PendulumState::downward_equilibrium();

  /// Bloch vector [x, y, z]^T where rho = 0.5*(I + x*sx + y*sy + z*sz).
  [[nodiscard]] Eigen::Vector3d bloch_vector() const noexcept;
};

struct CoupledStep1D {
  Real time = 0.0;
  CoupledState1D state;
  QuantumControl control;
  Real quantum_torque = 0.0;
  Real detuning = 0.0;
  Real purity = 1.0;
  PhysicalityReport physicality;
};

struct CoupledTrajectory1D {
  std::vector<CoupledStep1D> steps;
  QuantumTrajectoryDiagnostics diagnostics;
  Real min_purity = 1.0;

  [[nodiscard]] const CoupledState1D& final_state() const {
    return steps.back().state;
  }
};

using CoupledPolicy1D = std::function<QuantumControl(Real t, const CoupledState1D& state)>;

class CoupledSystem1D {
 public:
  CoupledSystem1D(
      HamiltonianParameters h_params = {},
      DecoherenceRates rates = {},
      PendulumParameters pendulum_params = {},
      Real transduction_eta = 1.0,
      PhysicalityTolerances tolerances = {});

  [[nodiscard]] const HamiltonianParameters& hamiltonian_parameters() const noexcept {
    return q_sim_.hamiltonian_parameters();
  }
  [[nodiscard]] const DecoherenceRates& decoherence_rates() const noexcept {
    return q_sim_.decoherence_rates();
  }
  [[nodiscard]] const PendulumParameters& pendulum_parameters() const noexcept {
    return pendulum_.parameters();
  }
  [[nodiscard]] Real transduction_eta() const noexcept { return eta_; }

  /// Evaluates coupled torque tau_quantum = eta * Tr(sigma_z * rho).
  [[nodiscard]] Real quantum_torque(const DensityMatrix2& rho) const noexcept;

  /// Simulates coupled 5D dynamics from t0 to t1 using joint RK4.
  [[nodiscard]] CoupledTrajectory1D simulate_trajectory(
      const CoupledState1D& initial_state,
      Real t0,
      Real t1,
      Real dt,
      const CoupledPolicy1D& policy = nullptr,
      const classical::ScalarControlFunc& disturbance_func = nullptr) const;

  /// Evaluates cost functional J(u) on a simulated trajectory given q*(t).
  [[nodiscard]] static Real evaluate_cost(
      const CoupledTrajectory1D& traj,
      const std::function<Real(Real t)>& q_ref_func,
      const OptimalControlWeights& weights = {});

 private:
  QuantumSimulator q_sim_;
  PendulumDynamics pendulum_;
  Real eta_ = 1.0;
};

// ============================================================================
// 2-Joint Coupled Quantum-Classical Robotic Arm (10D State Space)
// ============================================================================

struct TwoLinkQuantumControls {
  QuantumControl joint1;
  QuantumControl joint2;
};

struct CoupledState2D {
  std::array<DensityMatrix2, 2> rho = {DensityMatrix2::ground(), DensityMatrix2::ground()};
  TwoLinkArmState arm = TwoLinkArmState::downward_rest();

  [[nodiscard]] Eigen::Vector3d bloch_vector(size_t joint_idx) const;
};

struct CoupledStep2D {
  Real time = 0.0;
  CoupledState2D state;
  TwoLinkQuantumControls controls;
  Vector2d quantum_torque = Vector2d::Zero();
  Vector2d detuning = Vector2d::Zero();
  Real payload_mass = 0.0;
  std::array<Real, 2> purities = {1.0, 1.0};
  std::array<PhysicalityReport, 2> physicality;
};

struct CoupledTrajectory2D {
  std::vector<CoupledStep2D> steps;
  std::array<QuantumTrajectoryDiagnostics, 2> diagnostics;
  Real min_purity = 1.0;
  bool all_steps_physical = true;

  [[nodiscard]] const CoupledState2D& final_state() const {
    return steps.back().state;
  }
};

using CoupledPolicy2D = std::function<TwoLinkQuantumControls(Real t, const CoupledState2D& state)>;

class CoupledTwoLinkSystem {
 public:
  CoupledTwoLinkSystem(
      std::array<HamiltonianParameters, 2> h_params = {},
      std::array<DecoherenceRates, 2> rates = {},
      TwoLinkArmParameters arm_params = {},
      Vector2d transduction_eta = Vector2d{12.0, 6.0},
      PhysicalityTolerances tolerances = {});

  [[nodiscard]] const std::array<HamiltonianParameters, 2>& hamiltonian_parameters() const noexcept {
    return h_params_;
  }
  [[nodiscard]] const std::array<DecoherenceRates, 2>& decoherence_rates() const noexcept {
    return rates_;
  }
  [[nodiscard]] const TwoLinkArmParameters& arm_parameters() const noexcept {
    return arm_.parameters();
  }
  [[nodiscard]] const TwoLinkArmDynamics& arm_dynamics() const noexcept {
    return arm_;
  }
  [[nodiscard]] const Vector2d& transduction_eta() const noexcept { return eta_; }

  /// Evaluates coupled torques tau_j = eta_j * Tr(sigma_z * rho_j).
  [[nodiscard]] Vector2d quantum_torques(const std::array<DensityMatrix2, 2>& rhos) const noexcept;

  /// Simulates full 10D coupled dynamics with joint RK4 (no operator splitting).
  [[nodiscard]] CoupledTrajectory2D simulate_trajectory(
      const CoupledState2D& initial_state,
      Real t0,
      Real t1,
      Real dt,
      const CoupledPolicy2D& policy = nullptr,
      const PayloadMassFunc& payload_func = nullptr,
      const classical::TwoLinkTorqueFunc& disturbance_func = nullptr) const;

  /// Evaluates multi-objective cost functional J across both joints.
  [[nodiscard]] static Real evaluate_cost(
      const CoupledTrajectory2D& traj,
      const std::function<Vector2d(Real t)>& q_ref_func,
      const std::function<Vector2d(Real t)>& dq_ref_func = nullptr,
      const OptimalControlWeights& weights = {});

 private:
  std::array<HamiltonianParameters, 2> h_params_;
  std::array<DecoherenceRates, 2> rates_;
  std::array<QuantumSimulator, 2> q_sims_;
  TwoLinkArmDynamics arm_;
  Vector2d eta_;
};

}  // namespace qcontrol::coupled
