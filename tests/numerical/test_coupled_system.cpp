#include <cmath>
#include <numbers>

#include <gtest/gtest.h>

#include "qcontrol/coupled/coupled_system.hpp"
#include "qcontrol/numerical/integrator.hpp"

namespace qcontrol::coupled {

TEST(CoupledSystem1D, MatchesPaperBlochEquationsExactly) {
  // Verify that CoupledSystem1D (using DensityMatrix2) agrees with the exact
  // 5D real-valued Bloch ODE in Eq. (22) of the paper:
  //   dx/dt = Omega_y*z - Delta(q)*y - Gamma_2*x
  //   dy/dt = Delta(q)*x - Omega_x*z - Gamma_2*y
  //   dz/dt = Omega_x*y - Omega_y*x - gamma_1*(z - 1)
  //   dq/dt = v
  //   dv/dt = (eta*z - b*v - m*g*l*sin(q)) / J
  const quantum::HamiltonianParameters h_params{.delta_0 = 1.2, .kappa = 2.0};
  const quantum::DecoherenceRates rates{.gamma_1 = 0.3, .gamma_dephasing = 0.2};
  const classical::PendulumParameters pend{
      .mass = 0.5, .gravity = 9.81, .length = 0.5, .inertia = 0.25, .damping = 0.15};
  const Real eta = 2.0;

  CoupledSystem1D sys(h_params, rates, pend, eta);

  CoupledState1D init;
  init.rho = quantum::DensityMatrix2::plus();
  init.mechanical = classical::PendulumState{0.3, -0.2};

  auto policy = [](Real t, const CoupledState1D&) {
    return quantum::QuantumControl{
        .omega_x = 1.5 * std::cos(2.0 * t),
        .omega_y = -1.0 * std::sin(3.0 * t)};
  };

  const Real dt = 1e-3;
  const Real t_end = 1.5;
  const CoupledTrajectory1D traj = sys.simulate_trajectory(init, 0.0, t_end, dt, policy);

  EXPECT_TRUE(traj.diagnostics.all_steps_physical);
  EXPECT_LT(traj.diagnostics.max_hermiticity_error, 1e-12);
  EXPECT_LT(traj.diagnostics.max_trace_error, 1e-12);
  EXPECT_GE(traj.diagnostics.min_eigenvalue, -1e-12);

  // Independently integrate the 5D real-valued Bloch ODE from Eq. (22)
  using Vec5 = Eigen::Matrix<Real, 5, 1>;
  const Real gamma2 = 0.5 * rates.gamma_1 + 2.0 * rates.gamma_dephasing;
  auto bloch_rhs = [&](Real t, const Vec5& s) -> Vec5 {
    const Real x = s(0), y = s(1), z = s(2), q = s(3), v = s(4);
    const Real delta = h_params.delta_0 + h_params.kappa * std::sin(q);
    const Real ox = 1.5 * std::cos(2.0 * t);
    const Real oy = -1.0 * std::sin(3.0 * t);
    Vec5 ds;
    ds(0) = oy * z - delta * y - gamma2 * x;
    ds(1) = delta * x - ox * z - gamma2 * y;
    ds(2) = ox * y - oy * x - rates.gamma_1 * (z - 1.0);
    ds(3) = v;
    ds(4) = (eta * z - pend.damping * v - pend.mass * pend.gravity * pend.length * std::sin(q)) /
            pend.inertia;
    return ds;
  };

  Vec5 s0;
  s0 << 1.0, 0.0, 0.0, 0.3, -0.2;  // |+><+| has Bloch [1, 0, 0]
  const Vec5 s_final = numerical::rk4_integrate(bloch_rhs, 0.0, t_end, s0, dt);

  const auto b_final = traj.final_state().bloch_vector();
  EXPECT_NEAR(b_final(0), s_final(0), 1e-11);
  EXPECT_NEAR(b_final(1), s_final(1), 1e-11);
  EXPECT_NEAR(b_final(2), s_final(2), 1e-11);
  EXPECT_NEAR(traj.final_state().mechanical.theta, s_final(3), 1e-11);
  EXPECT_NEAR(traj.final_state().mechanical.omega, s_final(4), 1e-11);
}

TEST(CoupledTwoLinkSystem, BidirectionalCouplingDrivesArmAndPreservesPhysicality) {
  std::array<quantum::HamiltonianParameters, 2> h_params = {
      quantum::HamiltonianParameters{.delta_0 = 0.5, .kappa = 1.5},
      quantum::HamiltonianParameters{.delta_0 = 0.5, .kappa = 1.5}};
  std::array<quantum::DecoherenceRates, 2> rates = {
      quantum::DecoherenceRates{.gamma_1 = 0.15, .gamma_dephasing = 0.05},
      quantum::DecoherenceRates{.gamma_1 = 0.15, .gamma_dephasing = 0.05}};
  classical::TwoLinkArmParameters arm_params;
  Vector2d eta;
  eta << 12.0, 6.0;

  CoupledTwoLinkSystem sys(h_params, rates, arm_params, eta);
  CoupledState2D init;

  auto policy = [](Real t, const CoupledState2D&) {
    TwoLinkQuantumControls c;
    c.joint1 = {2.0 * std::sin(3.0 * t), 1.0};
    c.joint2 = {-1.5, 2.0 * std::cos(2.0 * t)};
    return c;
  };
  auto payload_pickup = [](Real t) { return t >= 1.0 ? 0.5 : 0.0; };

  const CoupledTrajectory2D traj = sys.simulate_trajectory(
      init, 0.0, 2.0, 1e-3, policy, payload_pickup);

  EXPECT_TRUE(traj.all_steps_physical);
  EXPECT_TRUE(traj.diagnostics[0].all_steps_physical);
  EXPECT_TRUE(traj.diagnostics[1].all_steps_physical);
  EXPECT_GE(traj.min_purity, 0.5 - 1e-12);
  EXPECT_LE(traj.min_purity, 1.0 + 1e-12);
  EXPECT_GT(std::abs(traj.final_state().arm.q1), 0.05);

  auto q_ref = [](Real) { return Vector2d{0.6, 0.4}; };
  const Real cost = CoupledTwoLinkSystem::evaluate_cost(traj, q_ref);
  EXPECT_GT(cost, 0.0);
}

TEST(CoupledTwoLinkSystem, PayloadPickupChangesTrajectorySignificantly) {
  std::array<quantum::HamiltonianParameters, 2> h_params = {
      quantum::HamiltonianParameters{.delta_0 = 0.5, .kappa = 1.5},
      quantum::HamiltonianParameters{.delta_0 = 0.5, .kappa = 1.5}};
  std::array<quantum::DecoherenceRates, 2> rates = {
      quantum::DecoherenceRates{.gamma_1 = 0.1, .gamma_dephasing = 0.05},
      quantum::DecoherenceRates{.gamma_1 = 0.1, .gamma_dephasing = 0.05}};
  classical::TwoLinkArmParameters arm_params;
  Vector2d eta;
  eta << 12.0, 6.0;

  CoupledTwoLinkSystem sys(h_params, rates, arm_params, eta);
  CoupledState2D init;
  auto policy = [](Real, const CoupledState2D&) {
    TwoLinkQuantumControls c;
    c.joint1 = {1.0, 0.5};
    c.joint2 = {0.5, -1.0};
    return c;
  };

  const auto traj_unloaded = sys.simulate_trajectory(
      init, 0.0, 1.5, 1e-3, policy, [](Real) { return 0.0; });
  const auto traj_loaded = sys.simulate_trajectory(
      init, 0.0, 1.5, 1e-3, policy, [](Real) { return 0.5; });

  const Vector2d diff =
      traj_unloaded.final_state().arm.positions() - traj_loaded.final_state().arm.positions();
  EXPECT_GT(diff.norm(), 0.05);
}

}  // namespace qcontrol::coupled
