#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "qcontrol/quantum/hamiltonian.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace qcontrol::quantum {

TEST(Hamiltonian, DetuningComputation) {
  HamiltonianParameters params{.delta_0 = 10.0, .kappa = 2.5};
  params.validate();

  EXPECT_DOUBLE_EQ(compute_detuning(params, 0.0), 10.0);
  EXPECT_NEAR(compute_detuning(params, 0.5 * std::numbers::pi), 12.5, 1e-12);
  EXPECT_NEAR(compute_detuning(params, -0.5 * std::numbers::pi), 7.5, 1e-12);
  EXPECT_NEAR(compute_detuning(params, std::numbers::pi), 10.0, 1e-12);
}

TEST(Hamiltonian, ParameterValidationRejectsNonFinite) {
  HamiltonianParameters p1{.delta_0 = std::numeric_limits<Real>::quiet_NaN(), .kappa = 1.0};
  EXPECT_FALSE(p1.is_valid());
  EXPECT_THROW(p1.validate(), std::invalid_argument);

  HamiltonianParameters p2{.delta_0 = 1.0, .kappa = std::numeric_limits<Real>::infinity()};
  EXPECT_FALSE(p2.is_valid());
  EXPECT_THROW(p2.validate(), std::invalid_argument);
}

TEST(Hamiltonian, IsHermitianAndTraceless) {
  const HamiltonianParameters params{.delta_0 = 5.0, .kappa = 1.5};
  const QuantumControl u_q{.omega_x = 2.0, .omega_y = -3.0};
  const Real theta = 0.75;

  const Matrix2cd H = compute_hamiltonian(params, theta, u_q);

  // Must be strictly Hermitian: H == H^\dagger
  const Real herm_err = (H - H.adjoint()).norm();
  EXPECT_LT(herm_err, 1e-14);

  // Must be traceless: Tr(H) == 0 because Pauli matrices are traceless
  EXPECT_NEAR(std::abs(H.trace()), 0.0, 1e-14);
}

TEST(Hamiltonian, ClosedFormSpectrum) {
  const Real delta = 3.0;
  const QuantumControl u_q{.omega_x = 4.0, .omega_y = 0.0};

  const Matrix2cd H = compute_hamiltonian(delta, u_q);

  // H = 0.5 * [4 sigma_x + 3 sigma_z]
  // Norm of Bloch vector = sqrt(4^2 + 3^2) = 5
  // Eigenvalues are +/- 0.5 * 5 = +/- 2.5
  const Eigen::SelfAdjointEigenSolver<Matrix2cd> solver(H);
  const auto& evals = solver.eigenvalues();

  EXPECT_NEAR(evals(0), -2.5, 1e-12);
  EXPECT_NEAR(evals(1), 2.5, 1e-12);
}

TEST(Hamiltonian, ZeroControlYieldsDetuningOnly) {
  const HamiltonianParameters params{.delta_0 = 8.0, .kappa = 0.0};
  const QuantumControl u_zero{};

  const Matrix2cd H = compute_hamiltonian(params, 0.0, u_zero);
  const Matrix2cd expected = 4.0 * sigma_z();

  EXPECT_LT((H - expected).norm(), 1e-14);
}

}  // namespace qcontrol::quantum
