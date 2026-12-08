"""Direct trajectory optimization (GRAPE / Differentiable Physics Shooting) baseline."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import torch

from ..coupled_arm_env import CoupledTwoLinkTorchEnv


def optimize_grape_direct(
    env: CoupledTwoLinkTorchEnv,
    state0: torch.Tensor,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    payload_seq: torch.Tensor,
    dt_ctrl: float = 0.02,
    substeps: int = 4,
    adam_iters: int = 180,
    lbfgs_iters: int = 25,
    lr: float = 0.08,
) -> Dict[str, object]:
    """
    Optimizes open-loop piecewise-constant controls u[t] in [-u_max, u_max]^4
    for a known fixed trajectory and payload schedule using exact BPTT through RK4.
    """
    t_start = time.perf_counter()
    n_steps = payload_seq.shape[0]
    u_max = env.cfg.u_max

    raw_u = torch.zeros((1, n_steps, 4), dtype=env.dtype, device=env.device, requires_grad=True)
    opt = torch.optim.Adam([raw_u], lr=lr)

    def rollout_and_loss() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        u_seq = u_max * torch.tanh(raw_u)
        states = [state0]
        curr = state0
        for k in range(n_steps):
            curr = env.step_interval(curr, u_seq[:, k, :], payload_seq[k : k + 1], dt_ctrl, substeps)
            states.append(curr)
        states_t = torch.stack(states, dim=1)  # [1, T+1, 10]
        metrics = env.compute_trajectory_cost(states_t, u_seq, q_ref.unsqueeze(0), dq_ref.unsqueeze(0), dt_ctrl)
        return metrics["total_cost"].squeeze(0), states_t.squeeze(0), u_seq.squeeze(0), metrics

    history = []
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_iters)
    for _ in range(adam_iters):
        opt.zero_grad()
        loss, _, _, _ = rollout_and_loss()
        loss.backward()
        opt.step()
        scheduler.step()
        history.append(float(loss.detach()))

    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS([raw_u], lr=0.4, max_iter=lbfgs_iters)

        def closure():
            lbfgs.zero_grad()
            loss, _, _, _ = rollout_and_loss()
            loss.backward()
            return loss

        lbfgs.step(closure)

    with torch.no_grad():
        loss, states_t, u_seq, metrics = rollout_and_loss()
        history.append(float(loss))

    elapsed = time.perf_counter() - t_start
    return {
        "name": "GRAPE (Direct Shooting)",
        "controls": u_seq.detach().cpu(),
        "states": states_t.detach().cpu(),
        "cost": float(loss.detach()),
        "rmse_q": float(metrics["rmse_q"].squeeze(0).detach()),
        "final_err": float(metrics["final_err"].squeeze(0).detach()),
        "ctrl_int": float(metrics["ctrl_int"].squeeze(0).detach()),
        "min_purity": float(metrics["min_purity"].squeeze(0).detach()),
        "train_time_s": elapsed,
        "loss_history": history,
    }
