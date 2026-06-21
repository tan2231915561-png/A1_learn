#!/usr/bin/env python3
import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import mujoco
except ImportError as exc:
    raise SystemExit(
        "MuJoCo Python package is missing. Install with: "
        "bash scripts/15_setup_mujoco_venv.sh && "
        "source .venv-mujoco/bin/activate"
    ) from exc


JOINT_ORDER = [
    "FR_hip", "FR_thigh", "FR_calf",
    "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
]
LEG_ORDER = ["FR", "FL", "RR", "RL"]
SIDE_SIGN = {"FR": -1.0, "FL": 1.0, "RR": -1.0, "RL": 1.0}
HIP_POSITION_BODY = {
    "FR": np.array([0.1805, -0.047, 0.0]),
    "FL": np.array([0.1805, 0.047, 0.0]),
    "RR": np.array([-0.1805, -0.047, 0.0]),
    "RL": np.array([-0.1805, 0.047, 0.0]),
}
FOOT_Y = {"FR": -0.1308, "FL": 0.1308, "RR": -0.1308, "RL": 0.1308}
FOOT_X = {"FR": 0.1805, "FL": 0.1805, "RR": -0.1805, "RL": -0.1805}
NORMAL_STAND_LEG = np.array([0.0, 0.651788953653, -1.303577907307], dtype=float)
NORMAL_STAND_Q = np.tile(NORMAL_STAND_LEG, 4)


@dataclass
class SensorSnapshot:
    q: np.ndarray = field(default_factory=lambda: np.zeros(12))
    dq: np.ndarray = field(default_factory=lambda: np.zeros(12))
    timestamp_sec: float = 0.0
    valid: bool = False
    ready_for_control: bool = False


@dataclass
class A1LowCmd:
    q_des: np.ndarray = field(default_factory=lambda: np.zeros(12))
    dq_des: np.ndarray = field(default_factory=lambda: np.zeros(12))
    kp: np.ndarray = field(default_factory=lambda: np.zeros(12))
    kd: np.ndarray = field(default_factory=lambda: np.zeros(12))
    tau_ff: np.ndarray = field(default_factory=lambda: np.zeros(12))
    enabled: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=bool))


class MujocoA1Adapter:
    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.joint_qpos_addr = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in JOINT_ORDER
        ]
        self.joint_qvel_addr = [
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in JOINT_ORDER
        ]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = np.array([0.0, 0.0, 0.34])
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        for index, q in zip(self.joint_qpos_addr, NORMAL_STAND_Q):
            self.data.qpos[index] = q
        self.data.ctrl[:] = NORMAL_STAND_Q
        mujoco.mj_forward(self.model, self.data)

    def read(self):
        q = np.array([self.data.qpos[index] for index in self.joint_qpos_addr])
        dq = np.array([self.data.qvel[index] for index in self.joint_qvel_addr])
        return SensorSnapshot(
            q=q,
            dq=dq,
            timestamp_sec=float(self.data.time),
            valid=True,
            ready_for_control=True,
        )

    def write(self, command):
        for i, enabled in enumerate(command.enabled):
            if enabled:
                if command.kp[i] > 0.0:
                    self.model.actuator_gainprm[i, 0] = command.kp[i]
                    self.model.actuator_biasprm[i, 1] = -command.kp[i]
                if command.kd[i] > 0.0:
                    self.model.dof_damping[self.joint_qvel_addr[i]] = command.kd[i]
                self.data.ctrl[i] = command.q_des[i]

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def base_x(self):
        return float(self.data.qpos[0])


def make_position_command(q_des, kp=30.0, kd=1.0):
    cmd = A1LowCmd()
    cmd.q_des = np.array(q_des, dtype=float)
    cmd.kp[:] = kp
    cmd.kd[:] = kd
    cmd.enabled[:] = True
    return cmd


def solve_leg_ik_body(leg, foot_body):
    foot_hip = foot_body - HIP_POSITION_BODY[leg]
    px, py, pz = foot_hip
    abad = 0.0838
    b2y = abad * SIDE_SIGN[leg]
    b3z = -0.2
    b4z = -0.2
    c2 = px * px + py * py + pz * pz
    shoulder_distance2 = c2 - abad * abad
    if shoulder_distance2 < -1e-12:
        raise RuntimeError(f"{leg} IK shoulder distance unreachable")
    b = math.sqrt(max(0.0, shoulder_distance2))
    if b > 0.4 + 1e-9:
        raise RuntimeError(f"{leg} IK reach unreachable")
    lateral_plane = py * py + pz * pz - b2y * b2y
    if lateral_plane < -1e-12:
        raise RuntimeError(f"{leg} IK lateral plane unreachable")
    l = math.sqrt(max(0.0, lateral_plane))
    q1 = math.atan2(pz * b2y + py * l, py * b2y - pz * l)
    temp = max(-1.0, min(1.0, (b3z * b3z + b4z * b4z - b * b) /
                         (2.0 * abs(b3z * b4z))))
    q3 = -(math.pi - math.acos(temp))
    a1 = py * math.sin(q1) - pz * math.cos(q1)
    a2 = px
    m1 = b4z * math.sin(q3)
    m2 = b3z + b4z * math.cos(q3)
    q2 = math.atan2(m1 * a1 + m2 * a2, m1 * a2 - m2 * a1)
    return np.array([q1, q2, q3])


def solve_robot_ik_body(feet_body):
    q = []
    for leg in LEG_ORDER:
        q.extend(solve_leg_ik_body(leg, feet_body[leg]))
    return np.array(q, dtype=float)


def gait_targets(t):
    freq = 0.6
    stride = 0.03
    lift = 0.02
    foot_z = -0.33
    x_bias = -0.03
    phases = {"FR": 0.0, "RL": 0.0, "FL": math.pi, "RR": math.pi}
    feet = {}
    for leg in LEG_ORDER:
        phase = (2.0 * math.pi * freq * t + phases[leg]) % (2.0 * math.pi)
        if phase < math.pi:
            s = phase / math.pi
            foot_x = FOOT_X[leg] + x_bias - 0.5 * stride + stride * s
            z = foot_z + lift * math.sin(math.pi * s)
        else:
            s = (phase - math.pi) / math.pi
            foot_x = FOOT_X[leg] + x_bias + 0.5 * stride - stride * s
            z = foot_z
        feet[leg] = np.array([foot_x, FOOT_Y[leg], z], dtype=float)
    q = solve_robot_ik_body(feet)
    return q


def run_trial(model_path, walk_sec):
    adapter = MujocoA1Adapter(model_path)
    stand_cmd = make_position_command(NORMAL_STAND_Q)
    for _ in range(int(1.0 / adapter.model.opt.timestep)):
        adapter.write(stand_cmd)
        adapter.step()
    start_x = adapter.base_x()
    steps = int(walk_sec / adapter.model.opt.timestep)
    for _ in range(steps):
        sensor = adapter.read()
        if not sensor.ready_for_control:
            raise RuntimeError("sensor snapshot is not ready for control")
        q_des = gait_targets(sensor.timestamp_sec)
        adapter.write(make_position_command(q_des))
        adapter.step()
    return adapter.base_x() - start_x, float(adapter.data.qpos[2])


def main():
    parser = argparse.ArgumentParser(description="A1_Base MuJoCo position-control walk demo.")
    parser.add_argument("--model", default=str(Path(__file__).with_name("a1_minimal.xml")))
    parser.add_argument("--walk-sec", type=float, default=4.0)
    parser.add_argument("--min-distance", type=float, default=0.02)
    args = parser.parse_args()

    model_path = Path(args.model)
    distance, height = run_trial(model_path, walk_sec=args.walk_sec)
    print(
        f"MUJOCO_WALK_RESULT forward_distance_m {distance:.5f} "
        f"base_height_m {height:.5f}"
    )
    if distance < args.min_distance:
        raise SystemExit(
            f"FAIL mujoco position walk moved {distance:.5f} m, "
            f"expected at least {args.min_distance:.5f} m"
        )
    if height < 0.18:
        raise SystemExit(
            f"FAIL mujoco position walk base height {height:.5f} m is too low"
        )
    print("PASS mujoco position walk moved forward")


if __name__ == "__main__":
    main()
