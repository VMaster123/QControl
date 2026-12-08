#pragma once

#ifdef _WIN32
  #ifdef QCONTROL_C_EXPORTS
    #define QCONTROL_API __declspec(dllexport)
  #else
    #define QCONTROL_API __declspec(dllimport)
  #endif
#else
  #define QCONTROL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  // Quantum actuator 1
  double delta0_1;
  double kappa_1;
  double gamma1_1;
  double gamma_phi_1;
  double eta_1;

  // Quantum actuator 2
  double delta0_2;
  double kappa_2;
  double gamma1_2;
  double gamma_phi_2;
  double eta_2;

  // 2-link planar arm
  double mass1;
  double mass2;
  double length1;
  double length2;
  double com1;
  double com2;
  double inertia1;
  double inertia2;
  double damping1;
  double damping2;
  double gravity;
} QControlTwoLinkConfig;

/// Returns default validated configuration.
QCONTROL_API QControlTwoLinkConfig qcontrol_default_two_link_config(void);

/// Advances the 10D coupled 2-link state
///   state = [x1, y1, z1, x2, y2, z2, q1, q2, dq1, dq2]
/// by `n_substeps` RK4 steps of size `dt_sub`, using constant controls
///   controls = [omega_x1, omega_y1, omega_x2, omega_y2]
/// and constant `payload_mass` (kg).
/// Returns 0 on success, non-zero on invalid arguments or non-physical state.
QCONTROL_API int qcontrol_step_two_link(
    const QControlTwoLinkConfig* cfg,
    const double* state_in,
    const double* controls,
    double payload_mass,
    double dt_sub,
    int n_substeps,
    double* state_out,
    double* out_purities,
    int* out_all_physical);

/// Rolls out `n_steps` control intervals of duration `dt_ctrl` each (split into
/// `substeps_per_ctrl` RK4 substeps).
/// Inputs:
///   state0[10]
///   controls_seq[n_steps * 4]
///   payload_seq[n_steps]
/// Outputs:
///   states_out[(n_steps + 1) * 10]
///   purities_out[(n_steps + 1) * 2]
///   out_all_physical (1 if every step satisfied DensityMatrix2 physicality)
QCONTROL_API int qcontrol_rollout_two_link(
    const QControlTwoLinkConfig* cfg,
    const double* state0,
    const double* controls_seq,
    const double* payload_seq,
    int n_steps,
    double dt_ctrl,
    int substeps_per_ctrl,
    double* states_out,
    double* purities_out,
    int* out_all_physical);

#ifdef __cplusplus
}
#endif
