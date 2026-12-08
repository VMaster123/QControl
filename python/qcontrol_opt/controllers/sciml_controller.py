"""Pure SciML closed-loop Neural-ODE feedback controller."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..coupled_arm_env import CoupledTwoLinkTorchEnv


def build_policy_features(
    state: torch.Tensor,
    q_ref_t: torch.Tensor,
    dq_ref_t: torch.Tensor,
    payload_est: torch.Tensor,
) -> torch.Tensor:
    """
    Extracts 15D normalized closed-loop feedback feature vector:
      [q - q*, dq - dq*, q, dq, x1, y1, z1, x2, y2, z2, payload_est]
    """
    q = state[:, 6:8]
    dq = state[:, 8:10]
    e_q = q - q_ref_t
    e_dq = dq - dq_ref_t
    bloch = state[:, 0:6]
    mp_feat = payload_est.view(-1, 1)
    return torch.cat([e_q, e_dq, q, dq, bloch, mp_feat], dim=-1)


class SciMLPolicyNet(nn.Module):
    """Smooth classical SciML feedback controller embedded inside the RK4 solver."""

    def __init__(self, in_dim: int = 15, hidden: int = 64, u_max: float = 8.0, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.u_max = u_max
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden, hidden, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden, 4, dtype=dtype),
        )
        # Linear error-feedback skip connection for well-conditioned initial gradients
        self.skip = nn.Linear(in_dim, 4, bias=False, dtype=dtype)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.skip.weight, mean=0.0, std=0.1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.u_max * torch.tanh(self.skip(feat) + self.net(feat))


def rollout_closed_loop(
    env: CoupledTwoLinkTorchEnv,
    policy: nn.Module,
    state0: torch.Tensor,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    payload_seq: torch.Tensor,
    payload_obs_seq: Optional[torch.Tensor] = None,
    dt_ctrl: float = 0.02,
    substeps: int = 4,
) -> Dict[str, torch.Tensor]:
    """
    Rolls out a closed-loop policy [B, 15] -> [B, 4] inside the coupled RK4 simulator.
    q_ref, dq_ref: [B, T+1, 2] or [T+1, 2]
    payload_seq: [B, T] or [T]
    """
    batch = state0.shape[0]
    n_steps = payload_seq.shape[-1]
    if q_ref.dim() == 2:
        q_ref = q_ref.unsqueeze(0).expand(batch, -1, -1)
        dq_ref = dq_ref.unsqueeze(0).expand(batch, -1, -1)
    if payload_seq.dim() == 1:
        payload_seq = payload_seq.unsqueeze(0).expand(batch, -1)
    if payload_obs_seq is None:
        payload_obs_seq = payload_seq
    elif payload_obs_seq.dim() == 1:
        payload_obs_seq = payload_obs_seq.unsqueeze(0).expand(batch, -1)

    states = [state0]
    controls = []
    curr = state0
    for k in range(n_steps):
        feat = build_policy_features(curr, q_ref[:, k, :], dq_ref[:, k, :], payload_obs_seq[:, k])
        u = policy(feat)
        controls.append(u)
        curr = env.step_interval(curr, u, payload_seq[:, k], dt_ctrl, substeps)
        states.append(curr)

    states_t = torch.stack(states, dim=1)
    controls_t = torch.stack(controls, dim=1)
    metrics = env.compute_trajectory_cost(states_t, controls_t, q_ref, dq_ref, dt_ctrl)
    return {"states": states_t, "controls": controls_t, **metrics}


def train_sciml_controller(
    env: CoupledTwoLinkTorchEnv,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    payload_range: tuple[float, float] = (0.0, 0.0),
    dt_ctrl: float = 0.02,
    substeps: int = 4,
    epochs: int = 160,
    batch_size: int = 8,
    lr: float = 3e-3,
    seed: int = 42,
    s0_base: Optional[torch.Tensor] = None,
) -> tuple[SciMLPolicyNet, Dict[str, object]]:
    """Trains SciMLPolicyNet via differentiable-physics BPTT over payload_range."""
    torch.manual_seed(seed)
    t_start = time.perf_counter()

    policy = SciMLPolicyNet(u_max=env.cfg.u_max, dtype=env.dtype).to(env.device)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_steps = q_ref.shape[0] - 1
    history: List[float] = []
    best_loss = float("inf")
    best_state = None

    for ep in range(epochs):
        opt.zero_grad()
        if s0_base is not None:
            s0 = s0_base.expand(batch_size, -1).clone()
        else:
            s0 = env.initial_state(batch_size)
        # Small initial state jitter for closed-loop stabilization robustness
        s0[:, 6:8] += 0.03 * torch.randn((batch_size, 2), dtype=env.dtype, device=env.device)

        lo, hi = payload_range
        if hi > lo:
            # Mix constant payload and mid-trajectory pickup schedules
            mp_vals = lo + (hi - lo) * torch.rand((batch_size, 1), dtype=env.dtype, device=env.device)
            p_seq = mp_vals.expand(batch_size, n_steps).clone()
            half_b = batch_size // 2
            if half_b > 0:
                t_pick_idx = n_steps // 3
                p_seq[:half_b, :t_pick_idx] = 0.0
        else:
            p_seq = torch.full((batch_size, n_steps), lo, dtype=env.dtype, device=env.device)

        out = rollout_closed_loop(env, policy, s0, q_ref, dq_ref, p_seq, p_seq, dt_ctrl, substeps)
        loss = out["total_cost"].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
        opt.step()
        scheduler.step()
        val = float(loss.detach())
        history.append(val)
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}

    if best_state is not None:
        policy.load_state_dict(best_state)
    elapsed = time.perf_counter() - t_start
    return policy, {"train_time_s": elapsed, "loss_history": history}
