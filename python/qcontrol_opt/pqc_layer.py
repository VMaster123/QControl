"""Differentiable Parameterized Quantum Circuit (PQC) layer in PyTorch + Qiskit verification."""

from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
import torch.nn as nn


class PQCLayer(nn.Module):
    """
    Exact differentiable Parameterized Quantum Circuit (Variational Quantum Network)
    in PyTorch using statevector simulation with data re-uploading.

    Architecture per layer l = 0..n_layers-1:
      1. Data encoding: RY(input_scale[l, q] * x[q]) on each qubit q
      2. Variational rotations: RY(theta[l, q]) followed by RZ(phi[l, q])
      3. Entanglement: ring CNOTs (q -> (q + 1) % n_qubits)
    Readout:
      Pauli-Z expectation value <Z_q> in [-1, 1] for each qubit q,
      plus optional nearest-neighbor <Z_q Z_{q+1}> parity correlations.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 3,
        include_zz_corr: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.include_zz_corr = include_zz_corr
        self.dtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64

        self.theta = nn.Parameter(
            0.2 * torch.randn((n_layers, n_qubits), dtype=dtype)
        )
        self.phi = nn.Parameter(
            0.2 * torch.randn((n_layers, n_qubits), dtype=dtype)
        )
        self.input_scale = nn.Parameter(
            torch.ones((n_layers, n_qubits), dtype=dtype)
        )

        # Precompute Z and ZZ diagonal masks over computational basis |0..2^n-1>
        dim = 1 << n_qubits
        basis = torch.arange(dim, dtype=torch.long)
        z_masks = []
        for q in range(n_qubits):
            # Big-endian convention: qubit 0 is MSB (matches Qiskit MSB ordering reversed;
            # we match Qiskit qubit index q explicitly in verify_against_qiskit)
            bit = (basis >> q) & 1
            z_masks.append(1.0 - 2.0 * bit.to(dtype))
        self.register_buffer("z_masks", torch.stack(z_masks, dim=0))  # [n_qubits, dim]

        if include_zz_corr and n_qubits >= 2:
            zz_masks = []
            for q in range(n_qubits):
                q_next = (q + 1) % n_qubits
                zz_masks.append(z_masks[q] * z_masks[q_next])
            self.register_buffer("zz_masks", torch.stack(zz_masks, dim=0))
        else:
            self.zz_masks = None

        # Precompute CNOT ring permutation index
        perm = torch.arange(dim, dtype=torch.long)
        for q in range(n_qubits):
            target = (q + 1) % n_qubits
            ctrl_mask = (perm >> q) & 1
            perm = perm ^ (ctrl_mask << target)
        # Note: sequential CNOTs q=0..n-1: apply one by one into a combined permutation
        seq_perm = torch.arange(dim, dtype=torch.long)
        for q in range(n_qubits):
            target = (q + 1) % n_qubits
            new_perm = torch.empty_like(seq_perm)
            for idx in range(dim):
                val = seq_perm[idx].item()
                if (val >> q) & 1:
                    val ^= 1 << target
                new_perm[idx] = val
            seq_perm = new_perm
        # Inverse permutation for gathering psi_new[new_idx] = psi[old_idx]
        inv_perm = torch.argsort(seq_perm)
        self.register_buffer("cnot_inv_perm", inv_perm)

    @property
    def output_dim(self) -> int:
        return self.n_qubits * (2 if (self.include_zz_corr and self.n_qubits >= 2) else 1)

    def _apply_ry(self, psi: torch.Tensor, angles: torch.Tensor, qubit: int) -> torch.Tensor:
        """Applies RY(angle) to `qubit` across batch [B, 2^n]."""
        half = 0.5 * angles
        c = torch.cos(half).to(self.cdtype).unsqueeze(-1)
        s = torch.sin(half).to(self.cdtype).unsqueeze(-1)

        dim = 1 << self.n_qubits
        stride = 1 << qubit
        # Reshape into [B, dim // (2*stride), 2, stride]
        view = psi.view(psi.shape[0], dim // (2 * stride), 2, stride)
        psi0 = view[:, :, 0, :]
        psi1 = view[:, :, 1, :]
        c = c.unsqueeze(-1)
        s = s.unsqueeze(-1)
        new0 = c * psi0 - s * psi1
        new1 = s * psi0 + c * psi1
        return torch.stack([new0, new1], dim=2).reshape(psi.shape[0], dim)

    def _apply_rz(self, psi: torch.Tensor, angles: torch.Tensor, qubit: int) -> torch.Tensor:
        """Applies RZ(angle) to `qubit` across batch [B, 2^n]."""
        half = 0.5 * angles
        e_minus = torch.complex(torch.cos(half), -torch.sin(half)).to(self.cdtype)
        e_plus = torch.complex(torch.cos(half), torch.sin(half)).to(self.cdtype)

        dim = 1 << self.n_qubits
        stride = 1 << qubit
        view = psi.view(psi.shape[0], dim // (2 * stride), 2, stride)
        psi0 = view[:, :, 0, :] * e_minus.view(-1, 1, 1)
        psi1 = view[:, :, 1, :] * e_plus.view(-1, 1, 1)
        return torch.stack([psi0, psi1], dim=2).reshape(psi.shape[0], dim)

    def statevector(self, x: torch.Tensor) -> torch.Tensor:
        """
        Simulates the circuit on batched inputs x: [B, n_qubits].
        Returns complex statevector psi: [B, 2^n_qubits].
        """
        batch = x.shape[0]
        dim = 1 << self.n_qubits
        psi = torch.zeros((batch, dim), dtype=self.cdtype, device=x.device)
        psi[:, 0] = 1.0 + 0.0j

        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                enc_angle = self.input_scale[layer, q] * x[:, q]
                psi = self._apply_ry(psi, enc_angle, q)

                th = self.theta[layer, q].expand(batch)
                ph = self.phi[layer, q].expand(batch)
                psi = self._apply_ry(psi, th, q)
                psi = self._apply_rz(psi, ph, q)

            # Ring CNOT entanglement
            psi = psi[:, self.cnot_inv_perm]

        return psi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns Pauli-Z (and optionally ZZ) expectation features [B, output_dim]."""
        psi = self.statevector(x)
        probs = (psi.real**2 + psi.imag**2).to(self.dtype)  # [B, dim]
        z_exp = probs @ self.z_masks.t()  # [B, n_qubits]
        if self.zz_masks is not None:
            zz_exp = probs @ self.zz_masks.t()
            return torch.cat([z_exp, zz_exp], dim=-1)
        return z_exp


def verify_pqc_against_qiskit(pqc: PQCLayer, sample_x: np.ndarray) -> float:
    """Cross-validates PQCLayer expectation values against Qiskit Statevector."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp, Statevector

    assert sample_x.shape == (pqc.n_qubits,)
    qc = QuantumCircuit(pqc.n_qubits)

    with torch.no_grad():
        th = pqc.theta.detach().cpu().numpy()
        ph = pqc.phi.detach().cpu().numpy()
        sc = pqc.input_scale.detach().cpu().numpy()

    for layer in range(pqc.n_layers):
        for q in range(pqc.n_qubits):
            qc.ry(float(sc[layer, q] * sample_x[q]), q)
            qc.ry(float(th[layer, q]), q)
            qc.rz(float(ph[layer, q]), q)
        for q in range(pqc.n_qubits):
            qc.cx(q, (q + 1) % pqc.n_qubits)

    sv = Statevector.from_instruction(qc)
    qiskit_exp: List[float] = []
    for q in range(pqc.n_qubits):
        # Qiskit Pauli string is ordered (q_{n-1} ... q_0)
        pauli = ["I"] * pqc.n_qubits
        pauli[pqc.n_qubits - 1 - q] = "Z"
        op = SparsePauliOp("".join(pauli))
        qiskit_exp.append(float(np.real(sv.expectation_value(op))))

    if pqc.zz_masks is not None:
        for q in range(pqc.n_qubits):
            q_next = (q + 1) % pqc.n_qubits
            pauli = ["I"] * pqc.n_qubits
            pauli[pqc.n_qubits - 1 - q] = "Z"
            pauli[pqc.n_qubits - 1 - q_next] = "Z"
            op = SparsePauliOp("".join(pauli))
            qiskit_exp.append(float(np.real(sv.expectation_value(op))))

    with torch.no_grad():
        torch_exp = pqc(torch.tensor(sample_x, dtype=pqc.dtype).unsqueeze(0)).squeeze(0).numpy()

    return float(np.max(np.abs(torch_exp - np.array(qiskit_exp))))
