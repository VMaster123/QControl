#include <gtest/gtest.h>

#include <cmath>

#include "qcontrol/quantum/density_matrix.hpp"
#include "qcontrol/quantum/fidelity.hpp"

namespace qcontrol::quantum {

TEST(Fidelity, PureStateFidelity) {
  const DensityMatrix2 ground = DensityMatrix2::ground();
  const DensityMatrix2 excited = DensityMatrix2::excited();
  const DensityMatrix2 plus = DensityMatrix2::plus();

  EXPECT_DOUBLE_EQ(pure_state_fidelity(ground, ground), 1.0);
  EXPECT_DOUBLE_EQ(pure_state_fidelity(ground, excited), 0.0);
  EXPECT_NEAR(pure_state_fidelity(ground, plus), 0.5, 1e-15);
  EXPECT_NEAR(pure_state_fidelity(plus, plus), 1.0, 1e-15);

  // Mixed target state must be rejected with informative exception
  const DensityMatrix2 mixed = DensityMatrix2::maximally_mixed();
  EXPECT_THROW((void)pure_state_fidelity(ground, mixed), std::invalid_argument);
}

TEST(Fidelity, UhlmannFidelitySymmetryAndPureReduction) {
  const DensityMatrix2 ground = DensityMatrix2::ground();
  const DensityMatrix2 excited = DensityMatrix2::excited();
  const DensityMatrix2 plus = DensityMatrix2::plus();
  const DensityMatrix2 mixed = DensityMatrix2::maximally_mixed();

  // Uhlmann fidelity on pure states must match Tr(rho * sigma)
  EXPECT_DOUBLE_EQ(state_fidelity(ground, ground), 1.0);
  EXPECT_DOUBLE_EQ(state_fidelity(ground, excited), 0.0);
  EXPECT_NEAR(state_fidelity(ground, plus), 0.5, 1e-15);

  // Symmetry: F(rho, sigma) == F(sigma, rho)
  EXPECT_DOUBLE_EQ(state_fidelity(ground, mixed), state_fidelity(mixed, ground));
  EXPECT_NEAR(state_fidelity(ground, mixed), 0.5, 1e-15);
  EXPECT_NEAR(state_fidelity(plus, mixed), 0.5, 1e-15);

  // Maximally mixed with itself: F(I/2, I/2) = 1.0
  EXPECT_DOUBLE_EQ(state_fidelity(mixed, mixed), 1.0);
}

TEST(Fidelity, TraceDistanceProperties) {
  const DensityMatrix2 ground = DensityMatrix2::ground();
  const DensityMatrix2 excited = DensityMatrix2::excited();
  const DensityMatrix2 plus = DensityMatrix2::plus();
  const DensityMatrix2 mixed = DensityMatrix2::maximally_mixed();

  // D(rho, rho) = 0
  EXPECT_NEAR(trace_distance(ground, ground), 0.0, 1e-15);
  EXPECT_NEAR(trace_distance(mixed, mixed), 0.0, 1e-15);

  // D(|0>, |1>) = 1 (orthogonal states)
  EXPECT_DOUBLE_EQ(trace_distance(ground, excited), 1.0);

  // D(|0><0|, |+><+|) = 1/sqrt(2) ~ 0.7071067811865475
  EXPECT_NEAR(trace_distance(ground, plus), 1.0 / std::sqrt(2.0), 1e-15);

  // D(|0><0|, I/2) = 0.5
  EXPECT_DOUBLE_EQ(trace_distance(ground, mixed), 0.5);

  // Symmetry: D(A, B) == D(B, A)
  EXPECT_DOUBLE_EQ(trace_distance(ground, plus), trace_distance(plus, ground));
}

TEST(Fidelity, PurityValues) {
  EXPECT_DOUBLE_EQ(state_purity(DensityMatrix2::ground()), 1.0);
  EXPECT_DOUBLE_EQ(state_purity(DensityMatrix2::excited()), 1.0);
  EXPECT_DOUBLE_EQ(state_purity(DensityMatrix2::plus()), 1.0);
  EXPECT_DOUBLE_EQ(state_purity(DensityMatrix2::maximally_mixed()), 0.5);
}

}  // namespace qcontrol::quantum
