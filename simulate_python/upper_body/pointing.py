"""Pointing by inverse kinematics on one 7-DoF G1 arm (shoulder 3, elbow 1, wrist 3).

Goal: stretch the arm from the shoulder toward the target and turn the hand so that its long axis
(x axis of <side>_wrist_yaw_link, along the rubber hand) aims at the target. Solved with damped least
squares on a private MjData copy of the live robot state, so the robot's current base pose and waist
are taken into account and the result is in joint space (what rt/arm_sdk would take on hardware).
"""
import mujoco
import numpy as np

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
TIP_OFFSET = np.array([0.13, 0.0, 0.0])   # rubber-hand tip in the wrist_yaw_link frame (m)
# Comfortable pointing posture used as the start and as a weak pull for the redundant DoF.
SEED = {"left": [-1.0, 0.25, 0.0, 1.2, 0.0, 0.0, 0.0], "right": [-1.0, -0.25, 0.0, 1.2, 0.0, 0.0, 0.0]}


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


class PointingIK:
    def __init__(self, m, side):
        self.m, self.side = m, side
        self.d = mujoco.MjData(m)
        self.names = [f"{side}_{j}_joint" for j in ARM_JOINTS]
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.names]
        if min(jids) < 0:
            raise ValueError(f"model has no full {side} arm ({self.names})")
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jids])
        self.lo, self.hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
        self.hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
        self.shoulder = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_shoulder_pitch_link")
        self.seed = np.clip(np.array(SEED[side]), self.lo, self.hi)
        # Arm length with the elbow straight (elbow ~ pi/2 on the G1; 0 is a right angle).
        q = np.zeros(7); q[3] = 1.5
        self._fk(self.d, m.qpos0, q)
        self.reach = float(np.linalg.norm(self.tip(self.d) - self.d.xpos[self.shoulder]))
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def _fk(self, d, qpos, q_arm):
        d.qpos[:] = qpos
        d.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def tip(self, d):
        return d.xpos[self.hand] + d.xmat[self.hand].reshape(3, 3) @ TIP_OFFSET

    def axis(self, d):
        return d.xmat[self.hand].reshape(3, 3)[:, 0].copy()

    def error_deg(self, d, target):
        """Angle between the hand axis and the line from the hand tip to the target (any MjData)."""
        to = _unit(np.asarray(target) - self.tip(d))
        return float(np.degrees(np.arccos(np.clip(self.axis(d) @ to, -1.0, 1.0))))

    def solve(self, qpos_live, target, q_init=None, iters=30, w_rot=0.3, damping=1e-2, pull=1e-3):
        """Return (arm joint angles, predicted pointing error in degrees)."""
        target = np.asarray(target, dtype=np.float64)
        q = np.clip(self.seed if q_init is None else np.asarray(q_init, dtype=np.float64), self.lo, self.hi)
        d = self.d
        for _ in range(iters):
            self._fk(d, qpos_live, q)
            sh, tip, ax = d.xpos[self.shoulder].copy(), self.tip(d), self.axis(d)
            dist = np.linalg.norm(target - sh)
            reach = min(0.95 * self.reach, 0.7 * dist)        # do not poke a near target
            e_pos = sh + _unit(target - sh) * reach - tip
            e_rot = np.cross(ax, _unit(target - tip))           # small-angle rotation taking ax onto the line
            mujoco.mj_jac(self.m, d, self._jp, self._jr, tip, self.hand)
            J = np.vstack([self._jp[:, self.dadr], w_rot * self._jr[:, self.dadr]])
            e = np.r_[e_pos, w_rot * e_rot]
            H = J.T @ J + (damping + pull) * np.eye(7)
            dq = np.linalg.solve(H, J.T @ e + pull * (self.seed - q))
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        self._fk(d, qpos_live, q)
        return q, self.error_deg(d, target)
