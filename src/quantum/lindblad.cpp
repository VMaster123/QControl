#include "qcontrol/quantum/lindblad.hpp"

#include <cmath>
#include <stdexcept>
#include <unsupported/Eigen/KroneckerProduct>
#include <unsupported/Eigen/MatrixFunctions>

namespace qcontrol::quantum {

bool DecoherenceRates::is_valid() const noexcept {
  return std::isfinite(gamma_1) && gamma_1 >= 0.0 &&
         std::isfinite(gamma_dephasing) && gamma_dephasing >= 0.0;
}

void DecoherenceRates::validate() const {
  if (!std::isfinite(gamma_1) || gamma_1 < 0.0) {
    throw std::invalid_argument("Amplitude damping rate gamma_1 must be finite and >= 0");
  }
  if (!std::isfinite(gamma_dephasing) || gamma_dephasing < 0.0) {
    throw std::invalid_argument("Dephasing rate gamma_dephasing must be finite and >= 0");
  }
}

Matrix2cd commutator_rhs(const Matrix2cd& H, const Matrix2cd& rho) noexcept {
  // -i [H, rho] = -i (H rho - rho H)
  const Complex minus_i{0.0, -1.0};
  return minus_i * (H * rho - rho * H);
}

Matrix2cd dissipator_action(const Matrix2cd& L, const Matrix2cd& rho) noexcept {
  // D[L](rho) = L rho L^dagger - 0.5 * (L^dagger L rho + rho L^dagger L)
  const Matrix2cd L_adj = L.adjoint();
  const Matrix2cd LdL = L_adj * L;
  const Matrix2cd anticomm = 0.5 * (LdL * rho + rho * LdL);
  return L * rho * L_adj - anticomm;
}

Matrix2cd lindblad_rhs(
    const Matrix2cd& H,
    const Matrix2cd& rho,
    const DecoherenceRates& rates) noexcept {
  Matrix2cd d_rho = commutator_rhs(H, rho);

  if (rates.gamma_1 > 0.0) {
    // Amplitude damping with L_1 = sigma_-
    d_rho += rates.gamma_1 * dissipator_action(sigma_minus(), rho);
  }
  if (rates.gamma_dephasing > 0.0) {
    // Pure dephasing with L_phi = sigma_z
    d_rho += rates.gamma_dephasing * dissipator_action(sigma_z(), rho);
  }

  return d_rho;
}

Matrix2cd lindblad_rhs(
    const Matrix2cd& H,
    const Matrix2cd& rho,
    const std::vector<Dissipator>& dissipators) noexcept {
  Matrix2cd d_rho = commutator_rhs(H, rho);

  for (const auto& d : dissipators) {
    if (d.rate > 0.0) {
      d_rho += d.rate * dissipator_action(d.operator_matrix, rho);
    }
  }

  return d_rho;
}

Vector4cd vectorize(const Matrix2cd& rho) noexcept {
  // Column-major: [rho(0,0), rho(1,0), rho(0,1), rho(1,1)]^T
  Vector4cd v;
  v(0) = rho(0, 0);
  v(1) = rho(1, 0);
  v(2) = rho(0, 1);
  v(3) = rho(1, 1);
  return v;
}

Matrix2cd unvectorize(const Vector4cd& vec) noexcept {
  Matrix2cd rho;
  rho(0, 0) = vec(0);
  rho(1, 0) = vec(1);
  rho(0, 1) = vec(2);
  rho(1, 1) = vec(3);
  return rho;
}

Matrix4cd liouvillian_superoperator(
    const Matrix2cd& H,
    const DecoherenceRates& rates) noexcept {
  std::vector<Dissipator> dissipators;
  if (rates.gamma_1 > 0.0) {
    dissipators.push_back(Dissipator{rates.gamma_1, sigma_minus()});
  }
  if (rates.gamma_dephasing > 0.0) {
    dissipators.push_back(Dissipator{rates.gamma_dephasing, sigma_z()});
  }
  return liouvillian_superoperator(H, dissipators);
}

Matrix4cd liouvillian_superoperator(
    const Matrix2cd& H,
    const std::vector<Dissipator>& dissipators) noexcept {
  const Matrix2cd I2 = Matrix2cd::Identity();
  const Complex minus_i{0.0, -1.0};

  // Coherent part: -i (I \otimes H - H^T \otimes I)
  Matrix4cd L_super = minus_i * (
      Eigen::kroneckerProduct(I2, H).eval() -
      Eigen::kroneckerProduct(H.transpose(), I2).eval());

  // Dissipative part: sum_k gamma_k [ L_k^* \otimes L_k - 0.5*(I \otimes L_k^\dagger L_k + (L_k^\dagger L_k)^T \otimes I) ]
  for (const auto& d : dissipators) {
    if (d.rate <= 0.0) {
      continue;
    }
    const Matrix2cd& L = d.operator_matrix;
    const Matrix2cd LdL = L.adjoint() * L;
    const Matrix4cd jump_term = Eigen::kroneckerProduct(L.conjugate(), L).eval();
    const Matrix4cd anticomm_term = 0.5 * (
        Eigen::kroneckerProduct(I2, LdL).eval() +
        Eigen::kroneckerProduct(LdL.transpose(), I2).eval());

    L_super += d.rate * (jump_term - anticomm_term);
  }

  return L_super;
}

Matrix2cd propagate_superoperator(
    const Matrix2cd& rho,
    const Matrix4cd& L,
    Real dt) {
  const Matrix4cd exp_L = (L * Complex{dt, 0.0}).exp();
  const Vector4cd vec_rho = vectorize(rho);
  const Vector4cd evolved_vec = exp_L * vec_rho;
  return unvectorize(evolved_vec);
}

}  // namespace qcontrol::quantum
