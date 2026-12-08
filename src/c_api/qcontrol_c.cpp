#define QCONTROL_C_EXPORTS
#include "qcontrol/c_api.h"

#include <algorithm>
#include <array>
#include <exception>

#include "qcontrol/coupled/coupled_system.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace {

using qcontrol::classical::TwoLinkArmParameters;
using qcontrol::classical::TwoLinkArmState;
using qcontrol::coupled::CoupledState2D;
using qcontrol::coupled::CoupledTwoLinkSystem;
using qcontrol::coupled::TwoLinkQuantumControls;
using qcontrol::numerical::Complex;
using qcontrol::numerical::Matrix2cd;
using qcontrol::numerical::Real;
using qcontrol::quantum::DecoherenceRates;
using qcontrol::quantum::DensityMatrix2;
using qcontrol::quantum::HamiltonianParameters;
using qcontrol::quantum::QuantumControl;

DensityMatrix2 density_from_bloch(double x, double y, double z) {
  Matrix2cd rho = 0.5 * (Matrix2cd::Identity() +
                         x * qcontrol::quantum::sigma_x() +
                         y * qcontrol::quantum::sigma_y() +
                         z * qcontrol::quantum::sigma_z());
  return DensityMatrix2{rho};
}

CoupledState2D unpack_state(const double* s) {
  CoupledState2D st;
  st.rho[0] = density_from_bloch(s[0], s[1], s[2]);
  st.rho[1] = density_from_bloch(s[3], s[4], s[5]);
  st.arm = TwoLinkArmState{s[6], s[7], s[8], s[9]};
  return st;
}

void pack_state(const CoupledState2D& st, double* out) {
  const auto b1 = st.bloch_vector(0);
  const auto b2 = st.bloch_vector(1);
  out[0] = b1(0);
  out[1] = b1(1);
  out[2] = b1(2);
  out[3] = b2(0);
  out[4] = b2(1);
  out[5] = b2(2);
  out[6] = st.arm.q1;
  out[7] = st.arm.q2;
  out[8] = st.arm.dq1;
  out[9] = st.arm.dq2;
}

CoupledTwoLinkSystem build_system(const QControlTwoLinkConfig& cfg) {
  std::array<HamiltonianParameters, 2> h_params = {
      HamiltonianParameters{cfg.delta0_1, cfg.kappa_1},
      HamiltonianParameters{cfg.delta0_2, cfg.kappa_2}};
  std::array<DecoherenceRates, 2> rates = {
      DecoherenceRates{cfg.gamma1_1, cfg.gamma_phi_1},
      DecoherenceRates{cfg.gamma1_2, cfg.gamma_phi_2}};
  TwoLinkArmParameters arm_params{
      .mass1 = cfg.mass1,
      .mass2 = cfg.mass2,
      .length1 = cfg.length1,
      .length2 = cfg.length2,
      .com1 = cfg.com1,
      .com2 = cfg.com2,
      .inertia1 = cfg.inertia1,
      .inertia2 = cfg.inertia2,
      .damping1 = cfg.damping1,
      .damping2 = cfg.damping2,
      .gravity = cfg.gravity,
  };
  qcontrol::numerical::Vector2d eta;
  eta << cfg.eta_1, cfg.eta_2;
  return CoupledTwoLinkSystem(h_params, rates, arm_params, eta);
}

}  // namespace

extern "C" {

QControlTwoLinkConfig qcontrol_default_two_link_config(void) {
  const TwoLinkArmParameters arm;
  return QControlTwoLinkConfig{
      .delta0_1 = 0.5,
      .kappa_1 = 1.5,
      .gamma1_1 = 0.15,
      .gamma_phi_1 = 0.05,
      .eta_1 = 14.0,
      .delta0_2 = 0.5,
      .kappa_2 = 1.5,
      .gamma1_2 = 0.15,
      .gamma_phi_2 = 0.05,
      .eta_2 = 6.0,
      .mass1 = arm.mass1,
      .mass2 = arm.mass2,
      .length1 = arm.length1,
      .length2 = arm.length2,
      .com1 = arm.com1,
      .com2 = arm.com2,
      .inertia1 = arm.inertia1,
      .inertia2 = arm.inertia2,
      .damping1 = arm.damping1,
      .damping2 = arm.damping2,
      .gravity = arm.gravity,
  };
}

int qcontrol_step_two_link(
    const QControlTwoLinkConfig* cfg,
    const double* state_in,
    const double* controls,
    double payload_mass,
    double dt_sub,
    int n_substeps,
    double* state_out,
    double* out_purities,
    int* out_all_physical) {
  if (!cfg || !state_in || !controls || !state_out || n_substeps <= 0 || dt_sub <= 0.0) {
    return -1;
  }
  try {
    const CoupledTwoLinkSystem sys = build_system(*cfg);
    const CoupledState2D st0 = unpack_state(state_in);
    const TwoLinkQuantumControls ctrls{
        QuantumControl{controls[0], controls[1]},
        QuantumControl{controls[2], controls[3]}};

    auto policy = [&ctrls](Real, const CoupledState2D&) { return ctrls; };
    auto payload = [payload_mass](Real) { return payload_mass; };

    const Real t_end = dt_sub * static_cast<Real>(n_substeps);
    const auto traj = sys.simulate_trajectory(st0, 0.0, t_end, dt_sub, policy, payload);

    pack_state(traj.final_state(), state_out);
    if (out_purities) {
      out_purities[0] = traj.final_state().rho[0].purity();
      out_purities[1] = traj.final_state().rho[1].purity();
    }
    if (out_all_physical) {
      *out_all_physical = traj.all_steps_physical ? 1 : 0;
    }
    return 0;
  } catch (const std::exception&) {
    return -2;
  }
}

int qcontrol_rollout_two_link(
    const QControlTwoLinkConfig* cfg,
    const double* state0,
    const double* controls_seq,
    const double* payload_seq,
    int n_steps,
    double dt_ctrl,
    int substeps_per_ctrl,
    double* states_out,
    double* purities_out,
    int* out_all_physical) {
  if (!cfg || !state0 || !controls_seq || !payload_seq || !states_out ||
      n_steps <= 0 || dt_ctrl <= 0.0 || substeps_per_ctrl <= 0) {
    return -1;
  }
  try {
    const CoupledTwoLinkSystem sys = build_system(*cfg);
    CoupledState2D curr = unpack_state(state0);
    pack_state(curr, states_out);
    if (purities_out) {
      purities_out[0] = curr.rho[0].purity();
      purities_out[1] = curr.rho[1].purity();
    }

    bool all_phys = curr.rho[0].physicality().is_physical() &&
                    curr.rho[1].physicality().is_physical();

    const Real dt_sub = dt_ctrl / static_cast<Real>(substeps_per_ctrl);
    for (int k = 0; k < n_steps; ++k) {
      const double* u_ptr = controls_seq + 4 * k;
      const double mp = payload_seq[k];
      const TwoLinkQuantumControls ctrls{
          QuantumControl{u_ptr[0], u_ptr[1]},
          QuantumControl{u_ptr[2], u_ptr[3]}};
      auto policy = [&ctrls](Real, const CoupledState2D&) { return ctrls; };
      auto payload = [mp](Real) { return mp; };

      const auto traj = sys.simulate_trajectory(curr, 0.0, dt_ctrl, dt_sub, policy, payload);
      curr = traj.final_state();
      if (!traj.all_steps_physical) {
        all_phys = false;
      }

      pack_state(curr, states_out + 10 * (k + 1));
      if (purities_out) {
        purities_out[2 * (k + 1)] = curr.rho[0].purity();
        purities_out[2 * (k + 1) + 1] = curr.rho[1].purity();
      }
    }

    if (out_all_physical) {
      *out_all_physical = all_phys ? 1 : 0;
    }
    return 0;
  } catch (const std::exception&) {
    return -2;
  }
}

}  // extern "C"
