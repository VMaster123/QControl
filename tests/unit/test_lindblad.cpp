#include <gtest/gtest.h>

#include <cmath>

#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/hamiltonian.hpp"
#include "qcontrol/quantum/lindblad.hpp"
#include "qcontrol/quantum/pauli.hpp"

namespace qcontrol::quantum {

TEST(Lindblad, DecoherenceRatesValidation) {
  DecoherenceRates valid_rates{.gamma_1 = 0.5, .gamma_dephasing = 0.1};
  EXPECT_TRUE(valid_rates.is_valid());
  EXPECT_NO_THROW(valid_rates.validate());
  EXPECT_FALSE(valid_rates.is_lossless());

  DecoherenceRates zero_rates{};
  EXPECT_TRUE(zero_rates.is_valid());
  EXPECT_TRUE(zero_rates.is_lossless());

  DecoherenceRates negative_rates{.gamma_1 = -0.1, .gamma_dephasing = 0.0};
  EXPECT_FALSE(negative_rates.is_valid());
  EXPECT_THROW(negative_rates.validate(), std::invalid_argument);
}

TEST(Lindblad, CommutatorIsHermitianAndTraceless) {
  const Matrix2cd H = 3.0 * sigma_x() + 2.0 * sigma_z();
  const DensityMatrix2 state = DensityMatrix2::plus();

  const Matrix2cd comm = commutator_rhs(H, state.matrix());

  // d/dt(rho) = -i [H, rho] is Hermitian: (-i [H, rho])^\dagger = i [rho^\dagger, H^\dagger] = i [rho, H] = -i [H, rho]
  const Real herm_err = (comm - comm.adjoint()).norm();
  EXPECT_LT(herm_err, 1e-14);

  // Trace of a commutator is always zero
  EXPECT_NEAR(std::abs(comm.trace()), 0.0, 1e-14);
}

TEST(Lindblad, AmplitudeDampingActionOnGroundAndExcitedStates) {
  const Matrix2cd sm = sigma_minus();

  // D[sigma_-](|0><0|) must be 0: ground state is dark / steady state of amplitude damping
  const DensityMatrix2 ground = DensityMatrix2::ground();
  const Matrix2cd d_ground = dissipator_action(sm, ground.matrix());
  EXPECT_LT(d_ground.norm(), 1e-15);

  // D[sigma_-](|1><1|) = |0><0| - |1><1| = [[1, 0], [0, -1]]
  // Population transfers from |1> to |0>
  const DensityMatrix2 excited = DensityMatrix2::excited();
  const Matrix2cd d_excited = dissipator_action(sm, excited.matrix());

  Matrix2cd expected;
  expected << Complex{1.0, 0.0}, Complex{0.0, 0.0},
              Complex{0.0, 0.0}, Complex{-1.0, 0.0};
  EXPECT_LT((d_excited - expected).norm(), 1e-15);

  // Trace must be zero: probability conservation
  EXPECT_NEAR(std::abs(d_excited.trace()), 0.0, 1e-15);
}

TEST(Lindblad, DephasingActionOnCoherencesAndPopulations) {
  const Matrix2cd sz = sigma_z();

  // Populations (diagonal elements) must have zero derivative under pure dephasing
  const DensityMatrix2 ground = DensityMatrix2::ground();
  EXPECT_LT(dissipator_action(sz, ground.matrix()).norm(), 1e-15);

  const DensityMatrix2 excited = DensityMatrix2::excited();
  EXPECT_LT(dissipator_action(sz, excited.matrix()).norm(), 1e-15);

  // On |+><+|, off-diagonal coherences rho_01 and rho_10 get multiplied by -2
  const DensityMatrix2 plus = DensityMatrix2::plus();
  const Matrix2cd d_plus = dissipator_action(sz, plus.matrix());

  Matrix2cd expected;
  expected << Complex{0.0, 0.0}, Complex{-1.0, 0.0},
              Complex{-1.0, 0.0}, Complex{0.0, 0.0};
  EXPECT_LT((d_plus - expected).norm(), 1e-15);
}

TEST(Lindblad, VectorizeUnvectorizeRoundtrip) {
  Matrix2cd m;
  m << Complex{1.2, 0.3}, Complex{-0.4, 0.7},
       Complex{-0.4, -0.7}, Complex{0.8, -0.3};

  const Vector4cd vec = vectorize(m);
  const Matrix2cd restored = unvectorize(vec);

  EXPECT_LT((m - restored).norm(), 1e-15);
}

TEST(Lindblad, LiouvillianSuperoperatorMatchesRhsExactly) {
  const Matrix2cd H = 2.0 * sigma_x() - 1.5 * sigma_y() + 4.0 * sigma_z();
  const DecoherenceRates rates{.gamma_1 = 0.8, .gamma_dephasing = 0.3};
  const DensityMatrix2 state = DensityMatrix2::plus();

  // 1. Direct differential RHS
  const Matrix2cd rhs_direct = lindblad_rhs(H, state.matrix(), rates);

  // 2. Superoperator action: unvectorize(L * vectorize(rho))
  const Matrix4cd L = liouvillian_superoperator(H, rates);
  const Matrix2cd rhs_super = unvectorize(L * vectorize(state.matrix()));

  EXPECT_LT((rhs_direct - rhs_super).norm(), 1e-14);
}

TEST(Lindblad, SuperoperatorPreservesTraceAnalytically) {
  // For any generator L of GKLS type, Tr(unvec(L * vec(rho))) == 0 for all rho
  const Matrix2cd H = 1.0 * sigma_x() + 3.0 * sigma_z();
  const DecoherenceRates rates{.gamma_1 = 1.2, .gamma_dephasing = 0.5};
  const Matrix4cd L = liouvillian_superoperator(H, rates);

  // Row vector corresponding to trace is vec(I)^dagger = [1, 0, 0, 1]
  const Vector4cd vec_I = vectorize(identity2());
  const auto tr_L = vec_I.adjoint() * L;

  EXPECT_LT(tr_L.norm(), 1e-14);
}

}  // namespace qcontrol::quantum
