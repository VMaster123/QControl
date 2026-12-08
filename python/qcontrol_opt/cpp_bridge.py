"""ctypes bridge to the compiled C++20 qcontrol_c shared library."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np


class QControlTwoLinkConfig(ctypes.Structure):
    _fields_ = [
        ("delta0_1", ctypes.c_double),
        ("kappa_1", ctypes.c_double),
        ("gamma1_1", ctypes.c_double),
        ("gamma_phi_1", ctypes.c_double),
        ("eta_1", ctypes.c_double),
        ("delta0_2", ctypes.c_double),
        ("kappa_2", ctypes.c_double),
        ("gamma1_2", ctypes.c_double),
        ("gamma_phi_2", ctypes.c_double),
        ("eta_2", ctypes.c_double),
        ("mass1", ctypes.c_double),
        ("mass2", ctypes.c_double),
        ("length1", ctypes.c_double),
        ("length2", ctypes.c_double),
        ("com1", ctypes.c_double),
        ("com2", ctypes.c_double),
        ("inertia1", ctypes.c_double),
        ("inertia2", ctypes.c_double),
        ("damping1", ctypes.c_double),
        ("damping2", ctypes.c_double),
        ("gravity", ctypes.c_double),
    ]


def find_qcontrol_c_library(repo_root: Optional[Path] = None) -> Path:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "build" / "libqcontrol_c.dll",
        repo_root / "build" / "bin" / "libqcontrol_c.dll",
        repo_root / "build" / "lib" / "libqcontrol_c.dll",
        repo_root / "build" / "qcontrol_c.dll",
        repo_root / "build" / "libqcontrol_c.so",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find qcontrol_c shared library. Searched: {[str(c) for c in candidates]}"
    )


class CppTwoLinkBridge:
    """Thin Python wrapper over C++20 CoupledTwoLinkSystem RK4 rollout."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        # Ensure MSYS2 UCRT64 runtime DLLs are discoverable on Windows
        ucrt_bin = Path(r"C:\msys64\ucrt64\bin")
        if os.name == "nt" and ucrt_bin.exists():
            os.add_dll_directory(str(ucrt_bin))

        resolved = find_qcontrol_c_library() if lib_path is None else Path(lib_path)
        self.lib = ctypes.CDLL(str(resolved))

        self.lib.qcontrol_default_two_link_config.restype = QControlTwoLinkConfig
        self.lib.qcontrol_default_two_link_config.argtypes = []

        c_double_p = ctypes.POINTER(ctypes.c_double)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_cfg_p = ctypes.POINTER(QControlTwoLinkConfig)

        self.lib.qcontrol_step_two_link.restype = ctypes.c_int
        self.lib.qcontrol_step_two_link.argtypes = [
            c_cfg_p,
            c_double_p,
            c_double_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            c_double_p,
            c_double_p,
            c_int_p,
        ]

        self.lib.qcontrol_rollout_two_link.restype = ctypes.c_int
        self.lib.qcontrol_rollout_two_link.argtypes = [
            c_cfg_p,
            c_double_p,
            c_double_p,
            c_double_p,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            c_double_p,
            c_double_p,
            c_int_p,
        ]

    def default_config(self) -> QControlTwoLinkConfig:
        return self.lib.qcontrol_default_two_link_config()

    def step(
        self,
        cfg: QControlTwoLinkConfig,
        state: np.ndarray,
        controls: np.ndarray,
        payload_mass: float,
        dt_sub: float,
        n_substeps: int,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        s_in = np.ascontiguousarray(state, dtype=np.float64)
        u_in = np.ascontiguousarray(controls, dtype=np.float64)
        s_out = np.zeros(10, dtype=np.float64)
        purities = np.zeros(2, dtype=np.float64)
        all_phys = ctypes.c_int(0)

        rc = self.lib.qcontrol_step_two_link(
            ctypes.byref(cfg),
            s_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(payload_mass),
            float(dt_sub),
            int(n_substeps),
            s_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            purities.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(all_phys),
        )
        if rc != 0:
            raise RuntimeError(f"qcontrol_step_two_link failed with code {rc}")
        return s_out, purities, bool(all_phys.value)

    def rollout(
        self,
        cfg: QControlTwoLinkConfig,
        state0: np.ndarray,
        controls_seq: np.ndarray,
        payload_seq: np.ndarray,
        dt_ctrl: float,
        substeps_per_ctrl: int,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        s0 = np.ascontiguousarray(state0, dtype=np.float64)
        u_seq = np.ascontiguousarray(controls_seq, dtype=np.float64)
        p_seq = np.ascontiguousarray(payload_seq, dtype=np.float64)
        n_steps = u_seq.shape[0]
        assert u_seq.shape == (n_steps, 4)
        assert p_seq.shape == (n_steps,)

        states_out = np.zeros((n_steps + 1, 10), dtype=np.float64)
        purities_out = np.zeros((n_steps + 1, 2), dtype=np.float64)
        all_phys = ctypes.c_int(0)

        rc = self.lib.qcontrol_rollout_two_link(
            ctypes.byref(cfg),
            s0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n_steps),
            float(dt_ctrl),
            int(substeps_per_ctrl),
            states_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            purities_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(all_phys),
        )
        if rc != 0:
            raise RuntimeError(f"qcontrol_rollout_two_link failed with code {rc}")
        return states_out, purities_out, bool(all_phys.value)
