"""SciML + Parameterized Quantum Circuit (PQC) + RL/Adaptive Hybrid Controller."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from ..coupled_arm_env import CoupledTwoLinkTorchEnv
from ..pqc_layer import PQCLayer
from .sciml_controller import build_policy_features, rollout_closed_loop


class SciMLPQCActorNet(nn.Module):
    """
    Hybrid Quantum-Classical SciML Policy:
      1. Classical encoder maps 15D feedback features -> 4D angles in [-pi, pi]
      2. 4-qubit, 3-layer Data-Reuploading PQCLayer generates 8 quantum expectation features
      3. SciML skip connection + classical residual fusion maps [PQC_out, features] -> u(t)
    Trained end-to-end via differentiable physics (SciML BPTT), and optionally
    fine-tuned with PPO critic under unknown/noisy payload disturbances.
    """

    def __init__(
        self,
        in_dim: int = 15,
        n_qubits: int = 4,
        n_layers: int = 2,
        u_max: float = 8.0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.u_max = u_max
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 24, dtype=dtype),
            nn.SiLU(),
            nn.Linear(24, n_qubits, dtype=dtype),
            nn.Tanh(),
        )
        self.pqc = PQCLayer(n_qubits=n_qubits, n_layers=n_layers, include_zz_corr=True, dtype=dtype)
        pqc_dim = self.pqc.output_dim

        self.fusion_net = nn.Sequential(
            nn.Linear(pqc_dim + in_dim, 48, dtype=dtype),
            nn.SiLU(),
            nn.Linear(48, 4, dtype=dtype),
        )
        self.skip = nn.Linear(in_dim, 4, bias=False, dtype=dtype)
        nn.init.normal_(self.skip.weight, mean=0.0, std=0.1)

        # Value head & exploration scale for optional Stage-2 RL/PPO fine-tuning
        self.log_std = nn.Parameter(torch.full((4,), -1.4, dtype=dtype))
        self.critic = nn.Sequential(
            nn.Linear(in_dim, 48, dtype=dtype),
            nn.Tanh(),
            nn.Linear(48, 1, dtype=dtype),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        angles = torch.pi * self.encoder(feat)
        q_feats = self.pqc(angles)
        fused = torch.cat([q_feats, feat], dim=-1)
        return self.u_max * torch.tanh(self.skip(feat) + self.fusion_net(fused))

    def get_action_and_value(
        self,
        feat: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.forward(feat)
        std = torch.exp(torch.clamp(self.log_std, -3.0, -0.3))
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(feat).squeeze(-1)
        return action, log_prob, entropy, value


def train_sciml_pqc_hybrid(
    env: CoupledTwoLinkTorchEnv,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    payload_range: tuple[float, float] = (0.0, 0.0),
    dt_ctrl: float = 0.02,
    substeps: int = 4,
    sciml_epochs: int = 120,
    ppo_refine_iters: int = 20,
    batch_size: int = 8,
    lr_sciml: float = 4e-3,
    lr_ppo: float = 6e-4,
    seed: int = 42,
    s0_base: torch.Tensor | None = None,
) -> tuple[SciMLPQCActorNet, Dict[str, object]]:
    """
    Two-stage SciML + PQC + RL Hybrid Training:
      Stage 1: Differentiable-physics BPTT through coupled Lindblad+Arm RK4
               optimizes both the PQC variational angles and SciML fusion weights.
      Stage 2: PPO fine-tuning against unmodeled payload observation noise / pickup shocks.
    """
    torch.manual_seed(seed)
    t_start = time.perf_counter()

    model = SciMLPQCActorNet(u_max=env.cfg.u_max, dtype=env.dtype).to(env.device)
    actor_params = (
        list(model.encoder.parameters())
        + list(model.pqc.parameters())
        + list(model.fusion_net.parameters())
        + list(model.skip.parameters())
    )
    opt = torch.optim.AdamW(actor_params, lr=lr_sciml, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sciml_epochs)

    n_steps = q_ref.shape[0] - 1
    history: List[float] = []
    best_loss = float("inf")
    best_state = None

    # ---- Stage 1: SciML Differentiable Physics Pre-training ----
    for _ in range(sciml_epochs):
        opt.zero_grad()
        s0 = s0_base.expand(batch_size, -1).clone() if s0_base is not None else env.initial_state(batch_size)
        s0[:, 6:8] += 0.03 * torch.randn((batch_size, 2), dtype=env.dtype, device=env.device)

        lo, hi = payload_range
        if hi > lo:
            mp_vals = lo + (hi - lo) * torch.rand((batch_size, 1), dtype=env.dtype, device=env.device)
            p_seq = mp_vals.expand(batch_size, n_steps).clone()
            half_b = batch_size // 2
            if half_b > 0:
                p_seq[:half_b, : n_steps // 3] = 0.0
        else:
            p_seq = torch.full((batch_size, n_steps), lo, dtype=env.dtype, device=env.device)

        out = rollout_closed_loop(env, model, s0, q_ref, dq_ref, p_seq, p_seq, dt_ctrl, substeps)
        loss = out["total_cost"].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor_params, 2.0)
        opt.step()
        scheduler.step()
        val = float(loss.detach())
        history.append(val)
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- Stage 2: PPO Robustness Fine-Tuning (under noisy payload estimates) ----
    if ppo_refine_iters > 0:
        ppo_opt = torch.optim.Adam(model.parameters(), lr=min(lr_ppo, 2e-4))
        c = env.cfg
        gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.12

        for _ in range(ppo_refine_iters):
            s = s0_base.expand(batch_size, -1).clone() if s0_base is not None else env.initial_state(batch_size)
            s[:, 6:8] += 0.03 * torch.randn((batch_size, 2), dtype=env.dtype, device=env.device)
            lo, hi = payload_range
            if hi > lo:
                mp_vals = lo + (hi - lo) * torch.rand((batch_size, 1), dtype=env.dtype, device=env.device)
                p_seq = mp_vals.expand(batch_size, n_steps).clone()
                p_seq[: batch_size // 2, : n_steps // 3] = 0.0
                # Simulate slight estimation lag/noise in payload_obs
                p_obs = torch.clamp(p_seq + 0.04 * torch.randn_like(p_seq), min=0.0)
            else:
                p_seq = torch.full((batch_size, n_steps), lo, dtype=env.dtype, device=env.device)
                p_obs = p_seq

            obs_buf, act_buf, logp_buf, rew_buf, val_buf = [], [], [], [], []
            ep_cost = torch.zeros(batch_size, dtype=env.dtype, device=env.device)

            with torch.no_grad():
                for k in range(n_steps):
                    feat = build_policy_features(
                        s,
                        q_ref[k : k + 1].expand(batch_size, -1),
                        dq_ref[k : k + 1].expand(batch_size, -1),
                        p_obs[:, k],
                    )
                    action, logp, _, val = model.get_action_and_value(feat)
                    u_exec = torch.clamp(action, -c.u_max, c.u_max)
                    s_next = env.step_interval(s, u_exec, p_seq[:, k], dt_ctrl, substeps)

                    q_err = torch.sum((s_next[:, 6:8] - q_ref[k + 1]) ** 2, dim=-1)
                    dq_err = torch.sum((s_next[:, 8:10] - dq_ref[k + 1]) ** 2, dim=-1)
                    u_sq = torch.sum(u_exec**2, dim=-1)
                    p1, p2 = env.purities(s_next)
                    pur_pen = (1.0 - p1) + (1.0 - p2)
                    step_cost = dt_ctrl * (
                        q_err + c.lambda_vel * dq_err + c.lambda_ctrl * u_sq + c.lambda_purity * pur_pen
                    )
                    ep_cost += step_cost
                    obs_buf.append(feat)
                    act_buf.append(action)
                    logp_buf.append(logp)
                    rew_buf.append(-step_cost)
                    val_buf.append(val)
                    s = s_next

                last_feat = build_policy_features(
                    s,
                    q_ref[-1:].expand(batch_size, -1),
                    dq_ref[-1:].expand(batch_size, -1),
                    p_obs[:, -1],
                )
                last_val = model.critic(last_feat).squeeze(-1)

            history.append(float(ep_cost.mean()))
            obs_t = torch.stack(obs_buf, dim=0)
            act_t = torch.stack(act_buf, dim=0)
            logp_t = torch.stack(logp_buf, dim=0)
            rew_t = torch.stack(rew_buf, dim=0)
            val_t = torch.stack(val_buf, dim=0)

            adv_t = torch.zeros_like(rew_t)
            last_gae = torch.zeros(batch_size, dtype=env.dtype, device=env.device)
            for t in reversed(range(n_steps)):
                next_v = last_val if t == n_steps - 1 else val_t[t + 1]
                delta = rew_t[t] + gamma * next_v - val_t[t]
                last_gae = delta + gamma * gae_lambda * last_gae
                adv_t[t] = last_gae
            ret_t = adv_t + val_t

            b_obs = obs_t.reshape(-1, obs_t.shape[-1])
            b_act = act_t.reshape(-1, 4)
            b_logp = logp_t.reshape(-1)
            b_adv = adv_t.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            b_ret = ret_t.reshape(-1)

            for _ in range(3):
                _, new_logp, entropy, new_val = model.get_action_and_value(b_obs, b_act)
                ratio = torch.exp(new_logp - b_logp)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                loss = -torch.min(surr1, surr2).mean() + 0.5 * ((new_val - b_ret) ** 2).mean() - 0.002 * entropy.mean()
                ppo_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ppo_opt.step()

        # Verify Stage 2 improved or preserved deterministic performance
        with torch.no_grad():
            lo, hi = payload_range
            s_eval = s0_base.expand(4, -1).clone() if s0_base is not None else env.initial_state(4)
            p_eval = torch.linspace(lo, hi, 4, dtype=env.dtype, device=env.device).unsqueeze(-1).expand(4, n_steps)
            eval_out = rollout_closed_loop(env, model, s_eval, q_ref, dq_ref, p_eval, p_eval, dt_ctrl, substeps)
            post_loss = float(eval_out["total_cost"].mean())

            # Compare against Stage-1 best checkpoint on the exact same eval batch
            curr_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if best_state is not None:
                model.load_state_dict(best_state)
                pre_out = rollout_closed_loop(env, model, s_eval, q_ref, dq_ref, p_eval, p_eval, dt_ctrl, substeps)
                pre_loss = float(pre_out["total_cost"].mean())
                if post_loss < pre_loss:
                    model.load_state_dict(curr_state)

    elapsed = time.perf_counter() - t_start
    return model, {"train_time_s": elapsed, "loss_history": history}
