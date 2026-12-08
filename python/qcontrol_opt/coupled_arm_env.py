"""Differentiable PyTorch coupled 2-joint Lindblad + Euler-Lagrange simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch

from .cpp_bridge import QControlTwoLinkConfig


@dataclass
class CoupledArmConfig:
    # Quantum actuator 1
    delta0_1: float = 0.5
    kappa_1: float = 1.5
    gamma1_1: float = 0.15
    gamma_phi_1: float = 0.05
    eta_1: float = 14.0

    # Quantum actuator 2
    delta0_2: float = 0.5
    kappa_2: float = 1.5
    gamma1_2: float = 0.15
    gamma_phi_2: float = 0.05
    eta_2: float = 6.0

    # 2-link planar arm (timescale-matched with reflected actuator inertia)
    mass1: float = 0.8
    mass2: float = 0.6
    length1: float = 0.5
    length2: float = 0.4
    com1: float = 0.25
    com2: float = 0.20
    inertia1: float = 0.15
    inertia2: float = 0.08
    damping1: float = 0.60
    damping2: float = 0.30
    gravity: float = 9.81

    # Control limits and cost functional weights (Eq. 24)
    u_max: float = 18.0
    lambda_vel: float = 0.05
    lambda_ctrl: float = 2e-4
    lambda_purity: float = 2e-2

    def to_c_config(self) -> QControlTwoLinkConfig:
        return QControlTwoLinkConfig(
            delta0_1=self.delta0_1,
            kappa_1=self.kappa_1,
            gamma1_1=self.gamma1_1,
            gamma_phi_1=self.gamma_phi_1,
            eta_1=self.eta_1,
            delta0_2=self.delta0_2,
            kappa_2=self.kappa_2,
            gamma1_2=self.gamma1_2,
            gamma_phi_2=self.gamma_phi_2,
            eta_2=self.eta_2,
            mass1=self.mass1,
            mass2=self.mass2,
            length1=self.length1,
            length2=self.length2,
            com1=self.com1,
            com2=self.com2,
            inertia1=self.inertia1,
            inertia2=self.inertia2,
            damping1=self.damping1,
            damping2=self.damping2,
            gravity=self.gravity,
        )


def minimum_jerk_reference(
    t: torch.Tensor,
    q_start: torch.Tensor,
    q_target: torch.Tensor,
    t_move: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Smooth C^2 minimum-jerk reference trajectory q*(t), dq*(t) from q_start to q_target."""
    s = torch.clamp(t / t_move, 0.0, 1.0)
    poly = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    dpoly = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / t_move
    dpoly = torch.where((t >= 0.0) & (t <= t_move), dpoly, torch.zeros_like(dpoly))

    diff = q_target - q_start
    q_ref = q_start + poly.unsqueeze(-1) * diff
    dq_ref = dpoly.unsqueeze(-1) * diff
    return q_ref, dq_ref


class CoupledTwoLinkTorchEnv:
    """
    Batched differentiable PyTorch simulator for the 10D coupled quantum-actuated
    2-joint planar robotic arm:
        state = [x1, y1, z1, x2, y2, z2, q1, q2, dq1, dq2]
        controls = [omega_x1, omega_y1, omega_x2, omega_y2]
    Matches C++ CoupledTwoLinkSystem bit-for-bit in float64.
    """

    def __init__(
        self,
        cfg: Optional[CoupledArmConfig] = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = cfg if cfg is not None else CoupledArmConfig()
        self.dtype = dtype
        self.device = torch.device(device)
        self.gamma2_1 = 0.5 * self.cfg.gamma1_1 + 2.0 * self.cfg.gamma_phi_1
        self.gamma2_2 = 0.5 * self.cfg.gamma1_2 + 2.0 * self.cfg.gamma_phi_2

    def initial_state(self, batch_size: int = 1) -> torch.Tensor:
        """Default initial state: both qubits in |0><0| (z=1) and arm at downward rest."""
        s = torch.zeros((batch_size, 10), dtype=self.dtype, device=self.device)
        s[:, 2] = 1.0  # z1 = 1
        s[:, 5] = 1.0  # z2 = 1
        return s

    def rhs(
        self,
        state: torch.Tensor,
        controls: torch.Tensor,
        payload_mass: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evaluates coupled 10D ODE right-hand side f(state, controls, payload_mass).
        Shapes:
            state: [B, 10]
            controls: [B, 4]
            payload_mass: [B] or scalar tensor
        """
        x1, y1, z1 = state[:, 0], state[:, 1], state[:, 2]
        x2, y2, z2 = state[:, 3], state[:, 4], state[:, 5]
        q1, q2, dq1, dq2 = state[:, 6], state[:, 7], state[:, 8], state[:, 9]

        ox1, oy1, ox2, oy2 = controls[:, 0], controls[:, 1], controls[:, 2], controls[:, 3]

        c = self.cfg
        # Quantum Bloch dynamics (Eq. 9) with configuration-dependent detuning (Eq. 3)
        delta1 = c.delta0_1 + c.kappa_1 * torch.sin(q1)
        delta2 = c.delta0_2 + c.kappa_2 * torch.sin(q2)

        dx1 = oy1 * z1 - delta1 * y1 - self.gamma2_1 * x1
        dy1 = delta1 * x1 - ox1 * z1 - self.gamma2_1 * y1
        dz1 = ox1 * y1 - oy1 * x1 - c.gamma1_1 * (z1 - 1.0)

        dx2 = oy2 * z2 - delta2 * y2 - self.gamma2_2 * x2
        dy2 = delta2 * x2 - ox2 * z2 - self.gamma2_2 * y2
        dz2 = ox2 * y2 - oy2 * x2 - c.gamma1_2 * (z2 - 1.0)

        # Quantum-to-mechanical torque: tau_j = eta_j * Tr(sigma_z * rho_j) = eta_j * z_j
        tau1 = c.eta_1 * z1
        tau2 = c.eta_2 * z2

        # 2-link arm Euler-Lagrange dynamics with payload_mass m_p
        mp = payload_mass
        m2_eff = c.mass2 + mp
        delta_iner = c.inertia2 + c.mass2 * c.com2**2 + mp * c.length2**2
        alpha = c.inertia1 + c.mass1 * c.com1**2 + m2_eff * c.length1**2 + delta_iner
        beta = c.length1 * (c.mass2 * c.com2 + mp * c.length2)

        cos2 = torch.cos(q2)
        sin2 = torch.sin(q2)
        M11 = alpha + 2.0 * beta * cos2
        M12 = delta_iner + beta * cos2
        M22 = delta_iner

        h = -beta * sin2
        c_term1 = h * dq2 * dq1 + h * (dq1 + dq2) * dq2
        c_term2 = -h * dq1 * dq1

        k1 = (c.mass1 * c.com1 + m2_eff * c.length1) * c.gravity
        k2 = (c.mass2 * c.com2 + mp * c.length2) * c.gravity
        sin1 = torch.sin(q1)
        sin12 = torch.sin(q1 + q2)
        g1 = k1 * sin1 + k2 * sin12
        g2 = k2 * sin12

        rhs1 = tau1 - c_term1 - c.damping1 * dq1 - g1
        rhs2 = tau2 - c_term2 - c.damping2 * dq2 - g2

        det = M11 * M22 - M12 * M12
        ddq1 = (M22 * rhs1 - M12 * rhs2) / det
        ddq2 = (-M12 * rhs1 + M11 * rhs2) / det

        return torch.stack([dx1, dy1, dz1, dx2, dy2, dz2, dq1, dq2, ddq1, ddq2], dim=-1)

    def rk4_step(
        self,
        state: torch.Tensor,
        controls: torch.Tensor,
        payload_mass: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        k1 = self.rhs(state, controls, payload_mass)
        k2 = self.rhs(state + 0.5 * dt * k1, controls, payload_mass)
        k3 = self.rhs(state + 0.5 * dt * k2, controls, payload_mass)
        k4 = self.rhs(state + dt * k3, controls, payload_mass)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def step_interval(
        self,
        state: torch.Tensor,
        controls: torch.Tensor,
        payload_mass: torch.Tensor,
        dt_ctrl: float,
        substeps: int = 4,
    ) -> torch.Tensor:
        dt_sub = dt_ctrl / substeps
        curr = state
        for _ in range(substeps):
            curr = self.rk4_step(curr, controls, payload_mass, dt_sub)
        return curr

    @staticmethod
    def purities(state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p1 = 0.5 * (1.0 + state[..., 0] ** 2 + state[..., 1] ** 2 + state[..., 2] ** 2)
        p2 = 0.5 * (1.0 + state[..., 3] ** 2 + state[..., 4] ** 2 + state[..., 5] ** 2)
        return p1, p2

    @staticmethod
    def bloch_norms_sq(state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r1 = state[..., 0] ** 2 + state[..., 1] ** 2 + state[..., 2] ** 2
        r2 = state[..., 3] ** 2 + state[..., 4] ** 2 + state[..., 5] ** 2
        return r1, r2

    def compute_trajectory_cost(
        self,
        states: torch.Tensor,
        controls_seq: torch.Tensor,
        q_ref: torch.Tensor,
        dq_ref: torch.Tensor,
        dt_ctrl: float,
    ) -> dict[str, torch.Tensor]:
        """
        Computes trapezoidal cost functional J (Eq. 24) and diagnostic metrics.
        states: [B, T+1, 10]
        controls_seq: [B, T, 4]
        q_ref, dq_ref: [B, T+1, 2] or [T+1, 2]
        """
        q = states[..., 6:8]
        dq = states[..., 8:10]
        track_q = torch.sum((q - q_ref) ** 2, dim=-1)
        track_dq = torch.sum((dq - dq_ref) ** 2, dim=-1)

        p1, p2 = self.purities(states)
        purity_pen = (1.0 - p1) + (1.0 - p2)

        u_sq = torch.sum(controls_seq**2, dim=-1)  # [B, T]

        # Trapezoidal rule for state terms + piecewise-constant integral for control
        c = self.cfg
        track_int = 0.5 * dt_ctrl * torch.sum(track_q[..., :-1] + track_q[..., 1:], dim=-1)
        vel_int = 0.5 * dt_ctrl * torch.sum(track_dq[..., :-1] + track_dq[..., 1:], dim=-1)
        purity_int = 0.5 * dt_ctrl * torch.sum(purity_pen[..., :-1] + purity_pen[..., 1:], dim=-1)
        ctrl_int = dt_ctrl * torch.sum(u_sq, dim=-1)

        total_cost = (
            track_int
            + c.lambda_vel * vel_int
            + c.lambda_ctrl * ctrl_int
            + c.lambda_purity * purity_int
        )
        rmse_q = torch.sqrt(torch.mean(torch.sum((q - q_ref) ** 2, dim=-1) / 2.0, dim=-1))
        final_err = torch.linalg.norm(q[..., -1, :] - q_ref[..., -1, :], dim=-1)
        min_purity = torch.minimum(torch.min(p1, dim=-1).values, torch.min(p2, dim=-1).values)

        return {
            "total_cost": total_cost,
            "track_int": track_int,
            "vel_int": vel_int,
            "ctrl_int": ctrl_int,
            "purity_int": purity_int,
            "rmse_q": rmse_q,
            "final_err": final_err,
            "min_purity": min_purity,
        }
