"""
End-to-end validation and benchmarking suite for 2-joint quantum-actuated
robotic arm control (Unloaded vs. Weight Pickup).

Run inside conda environment `quantum-transfer`:
    conda activate quantum-transfer
    python python/qcontrol_opt/validate_and_benchmark.py
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from qcontrol_opt.coupled_arm_env import (
    CoupledArmConfig,
    CoupledTwoLinkTorchEnv,
    minimum_jerk_reference,
)
from qcontrol_opt.cpp_bridge import CppTwoLinkBridge
from qcontrol_opt.pqc_layer import PQCLayer, verify_pqc_against_qiskit
from qcontrol_opt.controllers.grape_direct import optimize_grape_direct
from qcontrol_opt.controllers.sciml_controller import (
    rollout_closed_loop,
    train_sciml_controller,
)
from qcontrol_opt.controllers.pqc_rl_ppo import train_pqc_ppo
from qcontrol_opt.controllers.sciml_pqc_hybrid import train_sciml_pqc_hybrid


def make_initial_plus_state(env: CoupledTwoLinkTorchEnv, batch_size: int = 1) -> torch.Tensor:
    """
    Starts both qubits in |+><+| (Bloch [1, 0, 0] -> zero initial torque)
    and the 2-link arm at downward static equilibrium [0, 0, 0, 0].
    """
    s = torch.zeros((batch_size, 10), dtype=env.dtype, device=env.device)
    s[:, 0] = 1.0  # x1 = 1
    s[:, 3] = 1.0  # x2 = 1
    return s


def cross_validate_cpp_vs_torch(env: CoupledTwoLinkTorchEnv, dt_ctrl: float = 0.02, substeps: int = 4) -> float:
    """Verifies PyTorch RK4 simulator matches C++20 CoupledTwoLinkSystem via ctypes."""
    bridge = CppTwoLinkBridge()
    c_cfg = env.cfg.to_c_config()

    n_steps = 100
    rng = np.random.default_rng(7)
    u_np = rng.uniform(-3.0, 3.0, size=(n_steps, 4)).astype(np.float64)
    p_np = np.where(np.arange(n_steps) >= 35, 0.5, 0.0).astype(np.float64)
    s0_t = make_initial_plus_state(env, 1)
    s0_np = s0_t.squeeze(0).numpy().astype(np.float64)

    cpp_states, cpp_purities, all_phys = bridge.rollout(c_cfg, s0_np, u_np, p_np, dt_ctrl, substeps)
    assert all_phys, "C++ rollout reported non-physical density matrix step!"

    with torch.no_grad():
        curr = s0_t.clone()
        u_t = torch.tensor(u_np, dtype=env.dtype)
        p_t = torch.tensor(p_np, dtype=env.dtype)
        torch_states = [curr.squeeze(0).numpy()]
        for k in range(n_steps):
            curr = env.step_interval(curr, u_t[k : k + 1], p_t[k : k + 1], dt_ctrl, substeps)
            torch_states.append(curr.squeeze(0).numpy())
        torch_states_np = np.stack(torch_states, axis=0)

    max_diff = float(np.max(np.abs(cpp_states - torch_states_np)))
    assert max_diff < 1e-11, f"C++ vs PyTorch discrepancy too large: {max_diff}"
    return max_diff


def evaluate_in_cpp(
    bridge: CppTwoLinkBridge,
    env: CoupledTwoLinkTorchEnv,
    state0: torch.Tensor,
    controls: torch.Tensor,
    payload_seq: torch.Tensor,
    dt_ctrl: float,
    substeps: int,
) -> tuple[float, bool]:
    """Re-simulates a controller's output controls in C++20 to verify physicality and exactness."""
    c_cfg = env.cfg.to_c_config()
    s0_np = state0.squeeze(0).detach().cpu().numpy().astype(np.float64)
    u_np = controls.squeeze(0).detach().cpu().numpy().astype(np.float64)
    p_np = payload_seq.detach().cpu().numpy().astype(np.float64)
    cpp_states, _, all_phys = bridge.rollout(c_cfg, s0_np, u_np, p_np, dt_ctrl, substeps)
    return float(np.max(np.abs(cpp_states[-1]))), all_phys


def eval_closed_loop_metrics(
    env: CoupledTwoLinkTorchEnv,
    bridge: CppTwoLinkBridge,
    name: str,
    policy,
    s0: torch.Tensor,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    payload_seq: torch.Tensor,
    payload_obs_seq: torch.Tensor,
    dt_ctrl: float,
    substeps: int,
    train_time_s: float,
) -> Dict[str, object]:
    with torch.no_grad():
        out = rollout_closed_loop(
            env, policy, s0, q_ref, dq_ref, payload_seq, payload_obs_seq, dt_ctrl, substeps
        )
    _, cpp_phys = evaluate_in_cpp(bridge, env, s0, out["controls"], payload_seq, dt_ctrl, substeps)
    return {
        "name": name,
        "states": out["states"].squeeze(0).cpu(),
        "controls": out["controls"].squeeze(0).cpu(),
        "cost": float(out["total_cost"].squeeze(0)),
        "rmse_q": float(out["rmse_q"].squeeze(0)),
        "final_err": float(out["final_err"].squeeze(0)),
        "ctrl_int": float(out["ctrl_int"].squeeze(0)),
        "min_purity": float(out["min_purity"].squeeze(0)),
        "cpp_all_physical": cpp_phys,
        "train_time_s": train_time_s,
    }


def make_plots(
    t_grid: np.ndarray,
    q_ref_np: np.ndarray,
    unloaded_results: List[Dict[str, object]],
    pickup_results: List[Dict[str, object]],
    loss_histories: Dict[str, List[float]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "GRAPE (Direct Shooting)": "#1f77b4",
        "Pure SciML (Neural-ODE)": "#2ca02c",
        "PQC-RL (Model-Free PPO)": "#d62728",
        "SciML + PQC Hybrid": "#9467bd",
    }

    # 1. Trajectory Tracking Comparison (Unloaded vs Payload Pickup)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for col, (title, res_list) in enumerate([
        ("Task 1: Unloaded Movement (m_p = 0.0 kg)", unloaded_results),
        ("Task 2: Weight Pickup (m_p: 0 -> 0.5 kg at t=0.64 s)", pickup_results),
    ]):
        ax_q1, ax_q2 = axes[0, col], axes[1, col]
        ax_q1.plot(t_grid, q_ref_np[:, 0], "k--", lw=2.0, label="Reference q1*")
        ax_q2.plot(t_grid, q_ref_np[:, 1], "k--", lw=2.0, label="Reference q2*")
        for r in res_list:
            st = r["states"].numpy()
            c = colors.get(r["name"], None)
            ax_q1.plot(t_grid, st[:, 6], lw=1.8, color=c, label=f"{r['name']} (RMSE={r['rmse_q']:.3f})")
            ax_q2.plot(t_grid, st[:, 7], lw=1.8, color=c)
        if col == 1:
            ax_q1.axvline(0.64, color="orange", ls=":", lw=1.5, label="Pickup t=0.64 s")
            ax_q2.axvline(0.64, color="orange", ls=":", lw=1.5)
        ax_q1.set_title(title, fontsize=11, fontweight="bold")
        ax_q1.set_ylabel("Shoulder q1 (rad)")
        ax_q2.set_ylabel("Elbow q2 (rad)")
        ax_q2.set_xlabel("Time (s)")
        ax_q1.grid(True, alpha=0.3)
        ax_q2.grid(True, alpha=0.3)
        ax_q1.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_dir / "two_joint_tracking_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Quantum Purity & Control Torque Diagnostics (SciML+PQC Hybrid on Pickup)
    hybrid_pickup = next(r for r in pickup_results if r["name"] == "SciML + PQC Hybrid")
    st_h = hybrid_pickup["states"].numpy()
    u_h = hybrid_pickup["controls"].numpy()
    p1 = 0.5 * (1.0 + st_h[:, 0] ** 2 + st_h[:, 1] ** 2 + st_h[:, 2] ** 2)
    p2 = 0.5 * (1.0 + st_h[:, 3] ** 2 + st_h[:, 4] ** 2 + st_h[:, 5] ** 2)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(t_grid, 14.0 * st_h[:, 2], label="Torque Joint 1 (eta1 * z1)")
    axes[0].plot(t_grid, 6.0 * st_h[:, 5], label="Torque Joint 2 (eta2 * z2)")
    axes[0].axvline(0.64, color="orange", ls=":", lw=1.5, label="Pickup t=0.64 s")
    axes[0].set_ylabel("Torque (N*m)")
    axes[0].set_title("SciML + PQC Hybrid: Quantum-Actuated Torques, Purities & Pulses (Pickup Task)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_grid, p1, label="Purity Qubit 1")
    axes[1].plot(t_grid, p2, label="Purity Qubit 2")
    axes[1].set_ylabel("Purity Tr(rho^2)")
    axes[1].set_ylim(0.45, 1.03)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    t_ctrl = t_grid[:-1]
    axes[2].plot(t_ctrl, u_h[:, 0], label="Omega_x1")
    axes[2].plot(t_ctrl, u_h[:, 1], label="Omega_y1")
    axes[2].plot(t_ctrl, u_h[:, 2], label="Omega_x2")
    axes[2].plot(t_ctrl, u_h[:, 3], label="Omega_y2")
    axes[2].set_ylabel("Control (rad/s)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(fontsize=8, ncol=4)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "sciml_pqc_quantum_diagnostics.png", dpi=160)
    plt.close(fig)

    # 3. Training Loss Curves
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, hist in loss_histories.items():
        ax.plot(np.arange(1, len(hist) + 1), hist, lw=1.8, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration / Epoch")
    ax.set_ylabel("Objective Cost J (log scale)")
    ax.set_title("Optimization Convergence (Payload-Aware 2-Joint Control)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "optimization_convergence.png", dpi=160)
    plt.close(fig)


def main() -> int:
    print("=" * 78)
    print("QControl-HPC Continuation: 2-Joint Quantum-Classical Optimization Benchmark")
    print("=" * 78)

    cfg = CoupledArmConfig()
    env64 = CoupledTwoLinkTorchEnv(cfg, dtype=torch.float64)
    env = CoupledTwoLinkTorchEnv(cfg, dtype=torch.float32)
    bridge = CppTwoLinkBridge()

    # ------------------------------------------------------------------
    # Validation 1: C++20 shared library vs PyTorch RK4 simulator
    # ------------------------------------------------------------------
    cpp_diff = cross_validate_cpp_vs_torch(env64)
    print(f"[PASS] C++20 <-> PyTorch RK4 max 10D trajectory diff: {cpp_diff:.3e} (< 1e-11)", flush=True)

    # ------------------------------------------------------------------
    # Validation 2: PyTorch PQCLayer vs Qiskit Statevector
    # ------------------------------------------------------------------
    pqc_test = PQCLayer(n_qubits=4, n_layers=2, include_zz_corr=True, dtype=torch.float64)
    pqc_diff = verify_pqc_against_qiskit(pqc_test, np.array([0.4, -1.1, 0.85, -0.3]))
    assert pqc_diff < 1e-10, f"Qiskit cross-check failed: {pqc_diff}"
    print(f"[PASS] PyTorch PQCLayer <-> Qiskit Statevector max diff: {pqc_diff:.3e} (< 1e-10)", flush=True)

    # ------------------------------------------------------------------
    # Common 2-Joint Trajectory Setup (T = 2.0 s, dt = 0.04 s, 50 steps)
    # ------------------------------------------------------------------
    torch.set_num_threads(1)
    dt_ctrl = 0.04
    substeps = 2
    n_steps = 50
    t_grid = torch.linspace(0.0, n_steps * dt_ctrl, n_steps + 1, dtype=env.dtype)
    q_start = torch.tensor([0.0, 0.0], dtype=env.dtype)
    q_target = torch.tensor([0.75, 0.50], dtype=env.dtype)
    q_ref, dq_ref = minimum_jerk_reference(t_grid, q_start, q_target, t_move=1.4)
    s0 = make_initial_plus_state(env, 1)

    p_unloaded = torch.zeros(n_steps, dtype=env.dtype)
    # Pickup at t = 0.64 s (step 16): 0.0 kg -> 0.5 kg
    p_pickup = torch.zeros(n_steps, dtype=env.dtype)
    p_pickup[16:] = 0.5
    p_static_heavy = torch.full((n_steps,), 0.5, dtype=env.dtype)

    def log_row(r: Dict[str, object]) -> None:
        print(
            f"  {r['name']:26s} | J={r['cost']:.4f} | RMSE={r['rmse_q']:.4f} rad "
            f"| FinalErr={r['final_err']:.4f} | MinPur={r['min_purity']:.4f} "
            f"| Phys={r['cpp_all_physical']} | Time={r['train_time_s']:.1f}s",
            flush=True,
        )

    # ==================================================================
    # TASK 1: UNLOADED MOVEMENT (m_p = 0.0 kg)
    # ==================================================================
    print("\n--- Task 1: Unloaded 2-Joint Movement (m_p = 0.0 kg) ---", flush=True)
    grape_unloaded = optimize_grape_direct(
        env, s0, q_ref, dq_ref, p_unloaded, dt_ctrl, substeps, adam_iters=140, lbfgs_iters=0, lr=0.15
    )
    _, grape_unloaded["cpp_all_physical"] = evaluate_in_cpp(
        bridge, env, s0, grape_unloaded["controls"], p_unloaded, dt_ctrl, substeps * 4
    )
    log_row(grape_unloaded)

    sciml_u_net, sciml_u_info = train_sciml_controller(
        env, q_ref, dq_ref, payload_range=(0.0, 0.0), dt_ctrl=dt_ctrl, substeps=substeps, epochs=75, s0_base=s0
    )
    sciml_unloaded = eval_closed_loop_metrics(
        env, bridge, "Pure SciML (Neural-ODE)", sciml_u_net,
        s0, q_ref, dq_ref, p_unloaded, p_unloaded, dt_ctrl, substeps, sciml_u_info["train_time_s"]
    )
    log_row(sciml_unloaded)

    ppo_u_net, ppo_u_info = train_pqc_ppo(
        env, q_ref, dq_ref, payload_range=(0.0, 0.0), dt_ctrl=dt_ctrl, substeps=substeps, iterations=60, s0_base=s0
    )
    ppo_unloaded = eval_closed_loop_metrics(
        env, bridge, "PQC-RL (Model-Free PPO)", ppo_u_net,
        s0, q_ref, dq_ref, p_unloaded, p_unloaded, dt_ctrl, substeps, ppo_u_info["train_time_s"]
    )
    log_row(ppo_unloaded)

    hybrid_u_net, hybrid_u_info = train_sciml_pqc_hybrid(
        env, q_ref, dq_ref, payload_range=(0.0, 0.0), dt_ctrl=dt_ctrl, substeps=substeps,
        sciml_epochs=70, ppo_refine_iters=12, s0_base=s0
    )
    hybrid_unloaded = eval_closed_loop_metrics(
        env, bridge, "SciML + PQC Hybrid", hybrid_u_net,
        s0, q_ref, dq_ref, p_unloaded, p_unloaded, dt_ctrl, substeps, hybrid_u_info["train_time_s"]
    )
    log_row(hybrid_unloaded)

    unloaded_results = [grape_unloaded, sciml_unloaded, ppo_unloaded, hybrid_unloaded]

    # ==================================================================
    # TASK 2A: ZERO-SHOT WEIGHT PICKUP (Unloaded-trained -> 0.5 kg pickup)
    # ==================================================================
    print("\n--- Task 2A: Zero-Shot Degradation on 0.5 kg Pickup (Unadapted) ---", flush=True)
    with torch.no_grad():
        curr = s0.clone()
        st_list = [curr]
        for k in range(n_steps):
            curr = env.step_interval(curr, grape_unloaded["controls"][k : k + 1], p_pickup[k : k + 1], dt_ctrl, substeps)
            st_list.append(curr)
        st_g = torch.stack(st_list, dim=1)
        m_g = env.compute_trajectory_cost(st_g, grape_unloaded["controls"].unsqueeze(0), q_ref.unsqueeze(0), dq_ref.unsqueeze(0), dt_ctrl)
    zeroshot_results = [
        {
            "name": "GRAPE (Unadapted)",
            "cost": float(m_g["total_cost"].squeeze(0)),
            "rmse_q": float(m_g["rmse_q"].squeeze(0)),
            "final_err": float(m_g["final_err"].squeeze(0)),
        },
        eval_closed_loop_metrics(
            env, bridge, "Pure SciML (Unadapted)", sciml_u_net,
            s0, q_ref, dq_ref, p_pickup, p_unloaded, dt_ctrl, substeps, 0.0
        ),
        eval_closed_loop_metrics(
            env, bridge, "PQC-RL (Unadapted)", ppo_u_net,
            s0, q_ref, dq_ref, p_pickup, p_unloaded, dt_ctrl, substeps, 0.0
        ),
        eval_closed_loop_metrics(
            env, bridge, "SciML + PQC (Unadapted)", hybrid_u_net,
            s0, q_ref, dq_ref, p_pickup, p_unloaded, dt_ctrl, substeps, 0.0
        ),
    ]
    for r in zeroshot_results:
        print(f"  {r['name']:26s} | J={r['cost']:.4f} | RMSE={r['rmse_q']:.4f} rad | FinalErr={r['final_err']:.4f}", flush=True)

    # ==================================================================
    # TASK 2B: PAYLOAD-AWARE WEIGHT PICKUP (0.0 -> 0.5 kg & Static 0.5 kg)
    # ==================================================================
    print("\n--- Task 2B: Payload-Aware 2-Joint Movement (0 -> 0.5 kg Pickup) ---", flush=True)
    grape_pickup = optimize_grape_direct(
        env, s0, q_ref, dq_ref, p_pickup, dt_ctrl, substeps, adam_iters=140, lbfgs_iters=0, lr=0.15
    )
    _, grape_pickup["cpp_all_physical"] = evaluate_in_cpp(
        bridge, env, s0, grape_pickup["controls"], p_pickup, dt_ctrl, substeps * 4
    )
    log_row(grape_pickup)

    sciml_l_net, sciml_l_info = train_sciml_controller(
        env, q_ref, dq_ref, payload_range=(0.0, 0.7), dt_ctrl=dt_ctrl, substeps=substeps, epochs=80, s0_base=s0
    )
    sciml_pickup = eval_closed_loop_metrics(
        env, bridge, "Pure SciML (Neural-ODE)", sciml_l_net,
        s0, q_ref, dq_ref, p_pickup, p_pickup, dt_ctrl, substeps, sciml_l_info["train_time_s"]
    )
    log_row(sciml_pickup)

    ppo_l_net, ppo_l_info = train_pqc_ppo(
        env, q_ref, dq_ref, payload_range=(0.0, 0.7), dt_ctrl=dt_ctrl, substeps=substeps, iterations=60, s0_base=s0
    )
    ppo_pickup = eval_closed_loop_metrics(
        env, bridge, "PQC-RL (Model-Free PPO)", ppo_l_net,
        s0, q_ref, dq_ref, p_pickup, p_pickup, dt_ctrl, substeps, ppo_l_info["train_time_s"]
    )
    log_row(ppo_pickup)

    hybrid_l_net, hybrid_l_info = train_sciml_pqc_hybrid(
        env, q_ref, dq_ref, payload_range=(0.0, 0.7), dt_ctrl=dt_ctrl, substeps=substeps,
        sciml_epochs=75, ppo_refine_iters=12, s0_base=s0
    )
    hybrid_pickup = eval_closed_loop_metrics(
        env, bridge, "SciML + PQC Hybrid", hybrid_l_net,
        s0, q_ref, dq_ref, p_pickup, p_pickup, dt_ctrl, substeps, hybrid_l_info["train_time_s"]
    )
    log_row(hybrid_pickup)

    pickup_results = [grape_pickup, sciml_pickup, ppo_pickup, hybrid_pickup]

    # Also test generalization of payload-trained closed-loop policies on static 0.5 kg carry
    print("\n--- Task 2C: Generalization to Full-Trajectory 0.5 kg Carry ---")
    static_results = [
        eval_closed_loop_metrics(
            env, bridge, "Pure SciML (0.5 kg carry)", sciml_l_net,
            s0, q_ref, dq_ref, p_static_heavy, p_static_heavy, dt_ctrl, substeps, 0.0
        ),
        eval_closed_loop_metrics(
            env, bridge, "PQC-RL (0.5 kg carry)", ppo_l_net,
            s0, q_ref, dq_ref, p_static_heavy, p_static_heavy, dt_ctrl, substeps, 0.0
        ),
        eval_closed_loop_metrics(
            env, bridge, "SciML + PQC (0.5 kg carry)", hybrid_l_net,
            s0, q_ref, dq_ref, p_static_heavy, p_static_heavy, dt_ctrl, substeps, 0.0
        ),
    ]
    for r in static_results:
        print(
            f"  {r['name']:26s} | J={r['cost']:.4f} | RMSE={r['rmse_q']:.4f} rad "
            f"| FinalErr={r['final_err']:.4f} | MinPur={r['min_purity']:.4f}"
        )

    # Save metrics JSON & plots
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    def summarize(lst):
        return [
            {k: v for k, v in r.items() if k not in ("states", "controls", "loss_history")}
            for r in lst
        ]

    summary_payload = {
        "validation": {
            "cpp_vs_torch_max_diff": cpp_diff,
            "pqc_vs_qiskit_max_diff": pqc_diff,
        },
        "unloaded": summarize(unloaded_results),
        "zeroshot_pickup": summarize(zeroshot_results),
        "payload_pickup": summarize(pickup_results),
        "static_heavy_carry": summarize(static_results),
    }
    with open(out_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    loss_histories = {
        "GRAPE (Pickup)": grape_pickup["loss_history"],
        "Pure SciML (Payload-Aware)": sciml_l_info["loss_history"],
        "PQC-RL PPO (Payload-Aware)": ppo_l_info["loss_history"],
        "SciML + PQC Hybrid (Payload-Aware)": hybrid_l_info["loss_history"],
    }
    make_plots(t_grid.numpy(), q_ref.numpy(), unloaded_results, pickup_results, loss_histories, out_dir)
    print(f"\nSaved benchmark summary and plots to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
