"""Model-free Hybrid PQC + Classical PPO Reinforcement Learning agent."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..coupled_arm_env import CoupledTwoLinkTorchEnv
from ..pqc_layer import PQCLayer
from .sciml_controller import build_policy_features


class PQCActorCritic(nn.Module):
    """
    Hybrid Quantum-Classical Actor-Critic:
      - Feature encoder compresses 15D state/error vector -> 4D quantum angles in [-pi, pi]
      - 4-qubit, 3-layer data-reuploading PQCLayer extracts 8 quantum expectation features
      - Classical policy head maps [PQC features, raw features] -> action mean mu in [-u_max, u_max]^4
      - Classical Critic MLP estimates state value V(s)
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
            nn.Linear(in_dim, 32, dtype=dtype),
            nn.Tanh(),
            nn.Linear(32, n_qubits, dtype=dtype),
            nn.Tanh(),
        )
        self.pqc = PQCLayer(n_qubits=n_qubits, n_layers=n_layers, include_zz_corr=True, dtype=dtype)
        pqc_dim = self.pqc.output_dim
        self.actor_head = nn.Sequential(
            nn.Linear(pqc_dim + in_dim, 48, dtype=dtype),
            nn.Tanh(),
            nn.Linear(48, 4, dtype=dtype),
        )
        self.log_std = nn.Parameter(torch.full((4,), -0.6, dtype=dtype))

        self.critic = nn.Sequential(
            nn.Linear(in_dim, 64, dtype=dtype),
            nn.Tanh(),
            nn.Linear(64, 64, dtype=dtype),
            nn.Tanh(),
            nn.Linear(64, 1, dtype=dtype),
        )

    def actor_mean(self, feat: torch.Tensor) -> torch.Tensor:
        angles = torch.pi * self.encoder(feat)
        q_feats = self.pqc(angles)
        fused = torch.cat([q_feats, feat], dim=-1)
        return self.u_max * torch.tanh(self.actor_head(fused))

    def get_action_and_value(
        self,
        feat: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.actor_mean(feat)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5))
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(feat).squeeze(-1)
        return action, log_prob, entropy, value

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Deterministic evaluation action."""
        return self.actor_mean(feat)


def train_pqc_ppo(
    env: CoupledTwoLinkTorchEnv,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    payload_range: tuple[float, float] = (0.0, 0.0),
    dt_ctrl: float = 0.02,
    substeps: int = 4,
    iterations: int = 60,
    batch_envs: int = 8,
    ppo_epochs: int = 4,
    lr: float = 2e-3,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    seed: int = 42,
    s0_base: Optional[torch.Tensor] = None,
) -> tuple[PQCActorCritic, Dict[str, object]]:
    """Trains a model-free PQC Actor-Critic via PPO (no physics backprop)."""
    torch.manual_seed(seed)
    t_start = time.perf_counter()

    agent = PQCActorCritic(u_max=env.cfg.u_max, dtype=env.dtype).to(env.device)
    opt = torch.optim.Adam(agent.parameters(), lr=lr)

    n_steps = q_ref.shape[0] - 1
    c = env.cfg
    cost_history: List[float] = []

    for it in range(iterations):
        # Collect vectorized episodes under no_grad (pure model-free RL)
        if s0_base is not None:
            s = s0_base.expand(batch_envs, -1).clone()
        else:
            s = env.initial_state(batch_envs)
        s[:, 6:8] += 0.02 * torch.randn((batch_envs, 2), dtype=env.dtype, device=env.device)

        lo, hi = payload_range
        if hi > lo:
            mp_vals = lo + (hi - lo) * torch.rand((batch_envs, 1), dtype=env.dtype, device=env.device)
            p_seq = mp_vals.expand(batch_envs, n_steps).clone()
            half_b = batch_envs // 2
            if half_b > 0:
                p_seq[:half_b, : n_steps // 3] = 0.0
        else:
            p_seq = torch.full((batch_envs, n_steps), lo, dtype=env.dtype, device=env.device)

        obs_buf = []
        act_buf = []
        logp_buf = []
        rew_buf = []
        val_buf = []
        ep_cost = torch.zeros(batch_envs, dtype=env.dtype, device=env.device)

        with torch.no_grad():
            for k in range(n_steps):
                feat = build_policy_features(s, q_ref[k : k + 1].expand(batch_envs, -1), dq_ref[k : k + 1].expand(batch_envs, -1), p_seq[:, k])
                action, logp, _, val = agent.get_action_and_value(feat)
                u_exec = torch.clamp(action, -c.u_max, c.u_max)

                s_next = env.step_interval(s, u_exec, p_seq[:, k], dt_ctrl, substeps)

                # Step cost matching Eq. (24)
                q_err = torch.sum((s_next[:, 6:8] - q_ref[k + 1]) ** 2, dim=-1)
                dq_err = torch.sum((s_next[:, 8:10] - dq_ref[k + 1]) ** 2, dim=-1)
                u_sq = torch.sum(u_exec**2, dim=-1)
                p1, p2 = env.purities(s_next)
                pur_pen = (1.0 - p1) + (1.0 - p2)
                step_cost = dt_ctrl * (q_err + c.lambda_vel * dq_err + c.lambda_ctrl * u_sq + c.lambda_purity * pur_pen)

                ep_cost += step_cost
                obs_buf.append(feat)
                act_buf.append(action)
                logp_buf.append(logp)
                rew_buf.append(-step_cost)
                val_buf.append(val)
                s = s_next

            last_feat = build_policy_features(s, q_ref[-1:].expand(batch_envs, -1), dq_ref[-1:].expand(batch_envs, -1), p_seq[:, -1])
            last_val = agent.critic(last_feat).squeeze(-1)

        cost_history.append(float(ep_cost.mean()))

        obs_t = torch.stack(obs_buf, dim=0)    # [T, B, 15]
        act_t = torch.stack(act_buf, dim=0)    # [T, B, 4]
        logp_t = torch.stack(logp_buf, dim=0)  # [T, B]
        rew_t = torch.stack(rew_buf, dim=0)    # [T, B]
        val_t = torch.stack(val_buf, dim=0)    # [T, B]

        # Compute GAE advantages
        adv_t = torch.zeros_like(rew_t)
        last_gae = torch.zeros(batch_envs, dtype=env.dtype, device=env.device)
        for t in reversed(range(n_steps)):
            next_v = last_val if t == n_steps - 1 else val_t[t + 1]
            delta = rew_t[t] + gamma * next_v - val_t[t]
            last_gae = delta + gamma * gae_lambda * last_gae
            adv_t[t] = last_gae
        ret_t = adv_t + val_t

        # Flatten [T*B, ...]
        b_obs = obs_t.reshape(-1, obs_t.shape[-1])
        b_act = act_t.reshape(-1, 4)
        b_logp = logp_t.reshape(-1)
        b_adv = adv_t.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret_t.reshape(-1)

        for _ in range(ppo_epochs):
            _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs, b_act)
            ratio = torch.exp(new_logp - b_logp)
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = 0.5 * ((new_val - b_ret) ** 2).mean()
            loss = actor_loss + 0.5 * critic_loss - 0.005 * entropy.mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()

    elapsed = time.perf_counter() - t_start
    return agent, {"train_time_s": elapsed, "loss_history": cost_history}
