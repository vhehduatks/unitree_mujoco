"""Run a trained RL walking policy on the G1 in MuJoCo, in one process (PyTorch or ONNX).

Unlike unitree_mujoco.py, this does not use DDS / unitree_sdk2py: physics, PD control and
policy inference share one loop, so it runs on native Windows as well as macOS and Linux.

Two policies are bundled:
  --model 29dof (default)  unitree_rl_lab "Unitree-G1-29dof-Velocity" on the 29-DoF G1 (all joints,
                           480-dim observation with 5-step history). Mirrors unitree_rl_lab/deploy.
  --model 12dof            unitree_rl_gym G1 policy on the 12-DoF G1 (legs only, upper body welded,
                           47-dim observation with gait phase). Mirrors unitree_rl_gym deploy_mujoco.py.

Usage (from simulate_python/):
  python rl_policy_sim.py                             # 29-DoF, viewer + keyboard (Windows/Linux)
  mjpython rl_policy_sim.py                           # macOS: the viewer needs mjpython
  python rl_policy_sim.py --model 12dof
  python rl_policy_sim.py --cmd 0.5 0 0               # start walking forward at 0.5 m/s
  python rl_policy_sim.py --gamepad                   # left stick = vx/vy, right stick x = yaw
  python rl_policy_sim.py --headless --duration 10 --cmd 0.5 0 0   # self-check, no window
  python rl_policy_sim.py --policy policies/g1_29dof/velocity/v0/exported/policy.onnx  # onnxruntime backend
  python rl_policy_sim.py --device cuda               # torch on GPU (CPU is usually faster for batch 1)

Arms (29-DoF only, upper_body/): gestures and pointing blended over the policy's arm targets, like
rt/arm_sdk on the real G1. Type commands in the terminal or pass a timed --script:
  python rl_policy_sim.py --scene pointing            # scene with objects; then type: point red, wave_right, release
  python rl_policy_sim.py --scene pointing --headless --duration 12 --script "1:point red; 5:wave_right; 10:release"
  commands: list | <gesture> | point <target> [left|right] | point x y z | release | status | walk VX VY YAW | stop

Keys in the viewer window (click it first):
  Up / Down  or Numpad 8 / 2    forward speed  +/-
  Left / Right or Numpad 4 / 6  yaw rate (turn left / right)
  , / .      or Numpad 7 / 9    sideways speed (left / right)
  Home       or Numpad 5        stop (zero command)
  Backspace                     viewer reset (the robot is re-posed and the controller restarts)
"""
import argparse
import collections
import os
import platform
import sys
import time
import warnings

import mujoco
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "29dof": os.path.join(HERE, "policies", "g1_29dof", "g1_29dof.yaml"),
    "12dof": os.path.join(HERE, "policies", "g1", "g1.yaml"),
}
SCENES = {
    "flat": os.path.normpath(os.path.join(HERE, "..", "unitree_robots", "g1", "scene_29dof.xml")),
    "pointing": os.path.normpath(os.path.join(HERE, "..", "unitree_robots", "g1", "scene_29dof_pointing.xml")),
}

# GLFW key codes delivered by mujoco.viewer key_callback
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_HOME = 262, 263, 264, 265, 268
KEY_COMMA, KEY_PERIOD = 44, 46
KP_2, KP_4, KP_5, KP_6, KP_7, KP_8, KP_9 = 322, 324, 325, 326, 327, 328, 329


# ----------------------------------------------------------------------------- helpers
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    for k in ("policy_path", "xml_path", "deploy_yaml"):
        if k in cfg:
            cfg[k] = os.path.normpath(os.path.join(base, cfg[k]))
    cfg.setdefault("format", "rl_gym")
    return cfg


def load_policy(path, device):
    """Return f(obs: np.ndarray[n]) -> np.ndarray[m]. TorchScript (.pt) via PyTorch, .onnx via onnxruntime."""
    if path.lower().endswith(".onnx"):
        try:
            import onnxruntime as ort
        except ImportError:
            sys.exit("onnxruntime is not installed: pip install onnxruntime (or use the .pt policy)")
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return "onnxruntime " + ort.__version__, lambda o: sess.run(None, {name: o[None, :]})[0][0]

    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA requested but torch.cuda.is_available() is False (CPU-only torch build?)")
    torch.set_num_threads(1)  # batch-1 inference: threading overhead outweighs the gain
    dev = torch.device(device)
    with warnings.catch_warnings():  # torch>=2.9 marks jit.load deprecated; the policies are TorchScript
        warnings.simplefilter("ignore", FutureWarning)
        net = torch.jit.load(path, map_location=dev)
    net.eval()

    def run(o):
        with torch.inference_mode():
            return net(torch.from_numpy(o).unsqueeze(0).to(dev)).squeeze(0).cpu().numpy()
    return f"torch {torch.__version__} on {device}", run


def quat_rotate_inverse(q, v):
    """Rotate world vector v into the frame of (w, x, y, z) quaternion q."""
    qinv = np.zeros(4)
    mujoco.mju_negQuat(qinv, q)
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, dtype=np.float64), qinv)
    return out


def actuator_for_joint(m, jid):
    return next((a for a in range(m.nu)
                 if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == jid), -1)


class Imu:
    """Pelvis orientation / angular velocity: IMU sensors if the model has them, else the free joint."""

    def __init__(self, m):
        def adr(name):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
            return m.sensor_adr[sid] if sid >= 0 else None
        self.quat_adr, self.gyro_adr = adr("imu_quat"), adr("imu_gyro")

    def quat(self, d):
        return d.sensordata[self.quat_adr:self.quat_adr + 4] if self.quat_adr is not None else d.qpos[3:7]

    def gyro(self, d):  # base frame
        return d.sensordata[self.gyro_adr:self.gyro_adr + 3] if self.gyro_adr is not None else d.qvel[3:6]


# ----------------------------------------------------------------------------- controllers
class Controller:
    """Common part: policy joints <-> MuJoCo addresses, PD torque each physics step, policy every `decimation`."""

    def __init__(self, m, cfg, joint_ids, kps, kds, default, policy):
        self.m, self.cfg, self.policy = m, cfg, policy
        self.imu = Imu(m)
        self.qadr = np.array([m.jnt_qposadr[j] for j in joint_ids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in joint_ids])
        self.act_ids = np.array([actuator_for_joint(m, j) for j in joint_ids])
        if np.any(self.act_ids < 0):
            raise ValueError("every policy joint needs a motor actuator")
        self.kps = np.asarray(kps, dtype=np.float32)
        self.kds = np.asarray(kds, dtype=np.float32)
        self.default = np.asarray(default, dtype=np.float32)
        self.num_actions = len(joint_ids)
        self.joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_ids]
        self.stand_time = float(cfg.get("stand_time", 0.0))
        self.arm = None  # optional upper-body layer (upper_body.ArmLayer), see attach_arm()

        # Actuated joints outside the policy are held at their initial position (or a hand target).
        self.hold = []
        for a in range(m.nu):
            if a in self.act_ids or m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            j = m.actuator_trnid[a, 0]
            self.hold.append((a, m.jnt_qposadr[j], m.jnt_dofadr[j], m.qpos0[m.jnt_qposadr[j]],
                              mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)))
        if self.hold:
            print(f"[policy] {len(self.hold)} extra actuated joints held by PD "
                  f"(kp={cfg.get('hold_kp', 60.0)}, kd={cfg.get('hold_kd', 1.5)})")

    def reset(self, d):
        if self.cfg.get("init_default_pose", False):
            # Spawn in the policy's default pose (as in IsaacLab training resets). Ramping from the
            # straight-legged qpos0 while standing free tips the robot over; on hardware that ramp
            # (FixStand) is done while the robot hangs from a gantry.
            d.qpos[self.qadr] = self.default
            d.qvel[:] = 0
            mujoco.mj_forward(self.m, d)
        self.counter = 0
        self.policy_start = 0
        self.policy_on = self.stand_time <= 0
        self.q_start = d.qpos[self.qadr].astype(np.float32).copy()
        self.target = self.default.copy() if self.policy_on else self.q_start.copy()
        if self.arm is not None:
            self.arm.reset()
        if self.policy_on:
            self.reset_policy(d)

    def attach_arm(self, layer, gravity_comp=True):
        """Blend the layer's arm targets over the policy's (like rt/arm_sdk with weight motor_cmd[29].q)."""
        self.arm = layer
        self.arm_idx = np.array([self.joint_names.index(n) for n in layer.names])
        self.arm_gravity_comp = gravity_comp
        self.policy_arm = self.default[self.arm_idx].copy()   # the policy's own (unblended) arm targets
        self.policy_arm_vel = np.zeros_like(self.policy_arm)

    def observed_joints(self, d):
        """Joint pos/vel the policy observes. While the arm layer drives the arms, the policy sees the
        arm motion it commanded itself instead of the overridden one: walking policies were trained with
        their own arm motion and step around when they see unfamiliar arm poses. The arm's mass and
        motion still act on the body physically, so balance reacts through the IMU and leg states."""
        q = d.qpos[self.qadr].astype(np.float32)
        dq = d.qvel[self.vadr].astype(np.float32)
        if self.arm is not None and self.arm.weight > 0 and self.cfg.get("arm_mask_obs", True):
            w, i = self.arm.weight, self.arm_idx
            q[i] = (1 - w) * q[i] + w * self.policy_arm
            dq[i] = (1 - w) * dq[i] + w * self.policy_arm_vel
        return q, dq

    def rest_pose(self):
        return dict(zip(self.joint_names, self.default.astype(float)))

    def apply_torques(self, d):
        q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
        d.ctrl[self.act_ids] = (self.target - q) * self.kps - dq * self.kds
        if self.arm is not None and self.arm_gravity_comp and self.arm.weight > 0:
            # hold an outstretched arm on target: feed forward gravity/bias torque, scaled by the weight
            idx = self.arm_idx
            d.ctrl[self.act_ids[idx]] += self.arm.weight * d.qfrc_bias[self.vadr[idx]]
        hkp, hkd = self.cfg.get("hold_kp", 60.0), self.cfg.get("hold_kd", 1.5)
        hand = self.arm.hand_targets() if self.arm is not None else {}
        for a, qa, va, q0, name in self.hold:
            d.ctrl[a] = (hand.get(name, q0) - d.qpos[qa]) * hkp - d.qvel[va] * hkd

    def after_step(self, d, cmd):
        """Call after each mj_step."""
        self.counter += 1
        t = self.counter * self.m.opt.timestep
        if not self.policy_on:  # stand phase: ramp/hold toward the default pose (like unitree_rl_lab FixStand)
            r = min(1.0, t / self.stand_time)
            self.target = (1 - r) * self.q_start + r * self.default
            if t >= self.stand_time:
                self.policy_on = True
                self.policy_start = self.counter
                self.reset_policy(d)
                self.policy_step(d, cmd)
            return
        if (self.counter - self.policy_start) % self.decimation == 0:
            self.policy_step(d, cmd)
            if self.arm is not None:
                dt = self.decimation * self.m.opt.timestep
                raw = self.target[self.arm_idx].copy()
                self.policy_arm_vel = (raw - self.policy_arm) / dt
                self.policy_arm = raw
                self.arm.update(d, dt, raw)
                self.target[self.arm_idx] = self.arm.blend(raw)

    @property
    def time_to_policy(self):
        return self.stand_time


class RlGymController(Controller):
    """unitree_rl_gym G1 policy: 47-dim obs = ang_vel, gravity, cmd, q, dq, last action, gait phase."""

    def __init__(self, m, cfg, policy):
        ids = []
        for n in cfg["joint_names"]:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if jid < 0:
                raise ValueError(f"joint '{n}' not found in {cfg['xml_path']}")
            ids.append(jid)
        super().__init__(m, cfg, ids, cfg["kps"], cfg["kds"], cfg["default_angles"], policy)
        self.decimation = int(cfg["control_decimation"])
        self.num_obs = int(cfg["num_obs"])
        self.cmd_scale = np.array(cfg["cmd_scale"], dtype=np.float32)
        self.cmd_limits = (cfg["cmd_min"], cfg["cmd_max"])
        self.obs = np.zeros(self.num_obs, dtype=np.float32)

    def reset_policy(self, d):
        self.action = np.zeros(self.num_actions, dtype=np.float32)

    def policy_step(self, d, cmd):
        c, n = self.cfg, self.num_actions
        phase = (self.counter * self.m.opt.timestep) % c["gait_period"] / c["gait_period"]
        o = self.obs
        o[0:3] = self.imu.gyro(d) * c["ang_vel_scale"]
        o[3:6] = quat_rotate_inverse(self.imu.quat(d), [0, 0, -1])
        o[6:9] = cmd * self.cmd_scale
        o[9:9 + n] = (d.qpos[self.qadr] - self.default) * c["dof_pos_scale"]
        o[9 + n:9 + 2 * n] = d.qvel[self.vadr] * c["dof_vel_scale"]
        o[9 + 2 * n:9 + 3 * n] = self.action
        o[9 + 3 * n:9 + 3 * n + 2] = (np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase))
        self.action = np.asarray(self.policy(o), dtype=np.float32)
        self.target = self.action * c["action_scale"] + self.default


class IsaacLabController(Controller):
    """unitree_rl_lab policy driven by its deploy.yaml, mirroring unitree_rl_lab/deploy (C++):
    - joint_ids_map[i] = motor (= MuJoCo actuator) index of policy joint i
    - stiffness/damping are in motor order; default_joint_pos / action scale+offset in policy order
    - each observation term keeps its own history (oldest first), terms concatenated in yaml order;
      on reset every history slot is filled with the current value
    - last_action is the raw network output; target = raw * scale + offset
    """

    TERMS = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos_rel",
             "joint_vel_rel", "last_action", "gait_phase")

    def __init__(self, m, cfg, policy):
        with open(cfg["deploy_yaml"], "r", encoding="utf-8") as f:
            dep = yaml.safe_load(f)
        self.dep = dep
        jmap = [int(x) for x in dep["joint_ids_map"]]
        if m.nu < len(jmap):
            raise ValueError(f"model has {m.nu} actuators, policy needs {len(jmap)} (use the 29-DoF scene)")
        joint_ids = [m.actuator_trnid[a, 0] for a in jmap]
        stiff, damp = dep["stiffness"], dep["damping"]
        super().__init__(m, cfg, joint_ids, [stiff[a] for a in jmap], [damp[a] for a in jmap],
                         dep["default_joint_pos"], policy)

        self.step_dt = float(dep["step_dt"])
        self.decimation = max(1, round(self.step_dt / m.opt.timestep))
        act = dep["actions"]["JointPositionAction"]
        self.act_scale = np.asarray(act.get("scale") or [1.0] * self.num_actions, dtype=np.float32)
        self.act_offset = np.asarray(act.get("offset") or [0.0] * self.num_actions, dtype=np.float32)
        self.act_clip = np.asarray(act["clip"], dtype=np.float32) if act.get("clip") else None
        r = dep["commands"]["base_velocity"]["ranges"]
        lo = [r["lin_vel_x"][0], r["lin_vel_y"][0], r["ang_vel_z"][0]]
        hi = [r["lin_vel_x"][1], r["lin_vel_y"][1], r["ang_vel_z"][1]]
        # optional tighter limits from the wrapper config (never wider than the trained ranges)
        if cfg.get("cmd_min"):
            lo = list(np.maximum(lo, cfg["cmd_min"]))
        if cfg.get("cmd_max"):
            hi = list(np.minimum(hi, cfg["cmd_max"]))
        self.cmd_limits = (lo, hi)

        obs_cfg = dict(dep["observations"])
        self.scale_first = bool(obs_cfg.pop("scale_first", False))
        self.gym_history = bool(obs_cfg.pop("use_gym_history", False))
        self.terms = []
        for name, tc in obs_cfg.items():
            if name not in self.TERMS:
                raise ValueError(f"observation term '{name}' is not supported")
            tc = tc or {}
            self.terms.append(dict(
                name=name, params=tc.get("params") or {},
                scale=np.asarray(tc["scale"], dtype=np.float32) if tc.get("scale") is not None else None,
                clip=tc.get("clip"), hist=int(tc.get("history_length") or 1)))

    # --- observation terms (raw values, before clip/scale) ---
    def _term(self, d, t, cmd):
        name = t["name"]
        if name == "base_ang_vel":
            return np.asarray(self.imu.gyro(d), dtype=np.float32)
        if name == "projected_gravity":
            return quat_rotate_inverse(self.imu.quat(d), [0, 0, -1]).astype(np.float32)
        if name == "velocity_commands":
            lo, hi = self.cmd_limits
            return np.clip(np.asarray(cmd, dtype=np.float32), lo, hi)
        if name == "joint_pos_rel":
            return self.observed_joints(d)[0] - self.default
        if name == "joint_vel_rel":
            return self.observed_joints(d)[1]
        if name == "last_action":
            return self.action.copy()
        if name == "gait_phase":
            self.phase = (self.phase + self.step_dt / float(t["params"]["period"])) % 1.0
            return np.array([np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)], dtype=np.float32)

    def _process(self, t, v):
        if self.scale_first and t["scale"] is not None:
            v = v * t["scale"]
        if t["clip"]:
            v = np.clip(v, t["clip"][0], t["clip"][1])
        if not self.scale_first and t["scale"] is not None:
            v = v * t["scale"]
        return v

    def reset_policy(self, d):
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.phase = 0.0
        self.hist = []
        for t in self.terms:
            v = self._process(t, self._term(d, t, np.zeros(3)))
            self.hist.append(collections.deque([v] * t["hist"], maxlen=t["hist"]))

    def policy_step(self, d, cmd):
        for t, h in zip(self.terms, self.hist):
            h.append(self._process(t, self._term(d, t, cmd)))
        if self.gym_history:
            obs = np.concatenate([h[k] for k in range(self.terms[0]["hist"]) for h in self.hist])
        else:
            obs = np.concatenate([v for h in self.hist for v in h])
        self.action = np.asarray(self.policy(obs.astype(np.float32)), dtype=np.float32)
        target = self.action * self.act_scale + self.act_offset
        if self.act_clip is not None:
            target = np.clip(target, self.act_clip[:, 0], self.act_clip[:, 1])
        self.target = target


# ----------------------------------------------------------------------------- input
class Command:
    """Velocity command [vx, vy, yaw_rate] changed by viewer keys or a gamepad."""

    def __init__(self, limits, step, init, min_walk=0.0):
        self.lo = np.array(limits[0], dtype=np.float32)
        self.hi = np.array(limits[1], dtype=np.float32)
        self.step = np.array(step, dtype=np.float32)
        # Some policies stand still (only lean) when |(vx, vy)| is below a threshold; skip that band.
        self.min_walk = float(min_walk)
        self.value = np.clip(np.array(init, dtype=np.float32), self.lo, self.hi)
        self.changed = True

    def nudge(self, axis, sign):
        old = float(self.value[axis])
        new = round(old + sign * float(self.step[axis]), 3)
        if axis < 2 and self.min_walk > 0:
            others = abs(float(self.value[1 - axis]))
            if 0 < np.hypot(new, others) < self.min_walk and abs(new) > 1e-6:
                new = np.sign(new) * self.min_walk if abs(new) > abs(old) else 0.0
        self.value[axis] = np.clip(new, self.lo[axis], self.hi[axis])
        self.changed = True

    def set(self, v):
        v = np.clip(np.asarray(v, dtype=np.float32), self.lo, self.hi)
        n = float(np.hypot(v[0], v[1]))
        if self.min_walk > 0 and 0 < n < self.min_walk:
            v[:2] = np.clip(v[:2] * (self.min_walk / n), self.lo[:2], self.hi[:2])
        if np.any(np.abs(v - self.value) > 1e-3):
            self.value, self.changed = v, True

    def key_callback(self, key):
        table = {
            KEY_UP: (0, +1), KP_8: (0, +1), KEY_DOWN: (0, -1), KP_2: (0, -1),
            KEY_COMMA: (1, +1), KP_7: (1, +1), KEY_PERIOD: (1, -1), KP_9: (1, -1),
            KEY_LEFT: (2, +1), KP_4: (2, +1), KEY_RIGHT: (2, -1), KP_6: (2, -1),
        }
        if key in table:
            self.nudge(*table[key])
        elif key in (KEY_HOME, KP_5):
            self.set(np.zeros(3))

    def report(self):
        if self.changed:
            vx, vy, wz = self.value
            print(f"[cmd] vx={vx:+.2f} m/s  vy={vy:+.2f} m/s  yaw={wz:+.2f} rad/s")
            self.changed = False


class Gamepad:
    """Optional pygame gamepad: left stick y/x -> vx/vy, right stick x -> yaw (Xbox layout)."""

    def __init__(self, index, yaw_axis=None, dead=0.1):
        import pygame
        # SDL reports an Xbox pad's right stick x as axis 2 on Windows, 3 on Linux.
        self.yaw_axis = yaw_axis if yaw_axis is not None else (2 if platform.system() == "Windows" else 3)
        self.pg = pygame
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() <= index:
            raise RuntimeError("no gamepad found (run without --gamepad to use the keyboard)")
        self.js = pygame.joystick.Joystick(index)
        self.js.init()
        self.dead = dead
        print(f"[gamepad] {self.js.get_name()}")

    def _axis(self, i):
        v = self.js.get_axis(i) if i < self.js.get_numaxes() else 0.0
        return 0.0 if abs(v) < self.dead else v

    def read(self, cmd):
        self.pg.event.pump()
        ly, lx, rx = self._axis(1), self._axis(0), self._axis(self.yaw_axis)
        out = np.array([-ly, -lx, -rx], dtype=np.float32)
        cmd.set(np.where(out > 0, out * cmd.hi, -out * cmd.lo))


class Console:
    """Text commands from a timed script and (in the viewer) the terminal.

    walk VX VY YAW | stop | help | <arm command>  (arm commands: see upper_body/arm_layer.py; "list")
    Script: "1:point red; 5:wave_right; 9:walk 0.4 0 0; 12:release"  (sim time in seconds)
    """

    def __init__(self, cmd, arm, script=None, interactive=False):
        self.cmd, self.arm = cmd, arm
        self.events = []
        for part in (script or "").split(";"):
            if part.strip():
                t, _, text = part.partition(":")
                self.events.append((float(t), text.strip()))
        self.events.sort(key=lambda e: e[0])
        self.report_at = []   # sim times at which to print the arm status
        self.queue = None
        if interactive:
            import queue
            import threading
            self.queue = queue.Queue()

            def reader():
                for line in sys.stdin:
                    self.queue.put(line.strip().lstrip("﻿"))  # PowerShell pipes start with a BOM
            threading.Thread(target=reader, daemon=True).start()

    def handle(self, text, d):
        words = text.split()
        if not words:
            return
        verb = words[0].lower()
        try:
            if verb in ("help", "?"):
                msg = ("walk VX VY YAW | stop | release | point <target> [left|right] | point x y z | "
                       "<gesture> | list | status")
            elif verb == "walk":
                self.cmd.set([float(w) for w in words[1:4]])
                msg = None
            elif verb == "stop":
                self.cmd.set(np.zeros(3))
                msg = None
            elif self.arm is None:
                msg = "arm commands need the 29-DoF model"
            elif verb == "status":
                msg = self.arm.status(d)
            else:
                msg = self.arm.command(text, d)
                if verb != "list":
                    self.report_at.append(d.time + 2.5)
        except (ValueError, IndexError) as e:
            msg = f"error: {e}"
        if msg:
            print(f"[t={d.time:5.1f}] {msg}")
        self.cmd.report()

    def poll(self, d):
        while self.events and self.events[0][0] <= d.time:
            self.handle(self.events.pop(0)[1], d)
        while self.queue is not None and not self.queue.empty():
            self.handle(self.queue.get(), d)
        if self.report_at and self.report_at[0] <= d.time:
            self.report_at.pop(0)
            print(f"[t={d.time:5.1f}] {self.arm.status(d)}")


# ----------------------------------------------------------------------------- loops
def use_high_res_timer():
    """Windows sleeps in ~15.6 ms ticks by default; request 1 ms so real-time pacing works."""
    if platform.system() == "Windows":
        try:
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass


def run_headless(m, d, ctrl, cmd, duration, console=None):
    steps = int(duration / m.opt.timestep)
    settle = ctrl.time_to_policy + 2.0  # skip stand-up ramp and start-up transient
    t0 = time.perf_counter()
    vel_log, min_z = [], d.qpos[2]
    for i in range(steps):
        if console is not None and i % ctrl.decimation == 0:
            console.poll(d)
        ctrl.apply_torques(d)
        mujoco.mj_step(m, d)
        ctrl.after_step(d, cmd.value)
        min_z = min(min_z, d.qpos[2])
        if d.time > settle:
            vel_log.append(np.r_[quat_rotate_inverse(d.qpos[3:7], d.qvel[0:3])[:2], d.qvel[5]])
    wall = time.perf_counter() - t0
    mean = np.mean(vel_log, axis=0) if vel_log else np.zeros(3)
    fell = min_z < 0.5
    print(f"[headless] simulated {duration:.1f} s in {wall:.2f} s ({duration / wall:.1f}x real time)")
    print(f"[headless] cmd      vx={cmd.value[0]:+.2f} vy={cmd.value[1]:+.2f} yaw={cmd.value[2]:+.2f}")
    print(f"[headless] measured vx={mean[0]:+.2f} vy={mean[1]:+.2f} yaw={mean[2]:+.2f} (mean after {settle:.0f} s)")
    print(f"[headless] pelvis height final={d.qpos[2]:.3f} m min={min_z:.3f} m, travelled "
          f"x={d.qpos[0]:+.2f} y={d.qpos[1]:+.2f} m -> {'FELL' if fell else 'OK'}")
    if ctrl.arm is not None:
        print(f"[headless] {ctrl.arm.status(d)}")
    return 1 if fell else 0


def run_viewer(m, d, ctrl, cmd, gamepad, duration, console=None):
    import mujoco.viewer

    use_high_res_timer()
    with mujoco.viewer.launch_passive(m, d, key_callback=cmd.key_callback) as viewer:
        start = time.perf_counter()
        next_tick = start
        last_time = d.time
        chunk = ctrl.decimation
        while viewer.is_running() and (duration <= 0 or time.perf_counter() - start < duration):
            if d.time < last_time:  # viewer Backspace reset rewound the simulation
                ctrl.reset(d)
                print("[sim] reset")
            if gamepad is not None:
                gamepad.read(cmd)
            if console is not None:
                console.poll(d)
            cmd.report()
            for _ in range(chunk):  # one policy period of physics
                ctrl.apply_torques(d)
                mujoco.mj_step(m, d)
                ctrl.after_step(d, cmd.value)
            last_time = d.time
            viewer.sync()
            next_tick += chunk * m.opt.timestep
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:  # far behind (window dragged, breakpoint): resync instead of fast-forwarding
                next_tick = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(MODELS), default="29dof", help="bundled policy/model (default 29dof)")
    p.add_argument("--config", help="policy config yaml (overrides --model)")
    p.add_argument("--policy", help="override policy_path (.pt TorchScript or .onnx)")
    p.add_argument("--xml", help="override the MuJoCo scene xml")
    p.add_argument("--cmd", nargs=3, type=float, metavar=("VX", "VY", "YAW"), help="initial velocity command")
    p.add_argument("--device", default="cpu", help="torch device: cpu (default), cuda, cuda:0, mps")
    p.add_argument("--gamepad", action="store_true", help="read the command from a gamepad via pygame")
    p.add_argument("--gamepad-index", type=int, default=0)
    p.add_argument("--gamepad-yaw-axis", type=int, default=None,
                   help="axis id of the right stick x (default: 2 on Windows, 3 elsewhere; check with test/gamepad_test.py)")
    p.add_argument("--scene", choices=sorted(SCENES), help="29dof scene shortcut: pointing = objects to point at")
    p.add_argument("--script", help='timed commands, e.g. "1:point red; 5:wave_right; 9:walk 0.4 0 0; 12:release"')
    p.add_argument("--gestures", help="gesture yaml (default upper_body/gestures.yaml)")
    p.add_argument("--hand", default="none", help="hand plug-in for the arm layer (default none = rubber hands)")
    p.add_argument("--no-arm", action="store_true", help="disable the arm/gesture layer")
    p.add_argument("--no-console", action="store_true", help="viewer: do not read commands from the terminal")
    p.add_argument("--headless", action="store_true", help="no window; simulate as fast as possible and report")
    p.add_argument("--duration", type=float, default=0.0, help="seconds to run (headless default 10, viewer 0 = until closed)")
    args = p.parse_args()

    cfg = load_config(args.config or MODELS[args.model])
    if args.policy:
        cfg["policy_path"] = os.path.abspath(args.policy)
    if args.scene:
        cfg["xml_path"] = SCENES[args.scene]
    if args.xml:
        cfg["xml_path"] = os.path.abspath(args.xml)

    m = mujoco.MjModel.from_xml_path(cfg["xml_path"])
    m.opt.timestep = cfg["simulation_dt"]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    backend, policy = load_policy(cfg["policy_path"], args.device)
    ctrl_cls = {"rl_gym": RlGymController, "isaaclab": IsaacLabController}[cfg["format"]]
    ctrl = ctrl_cls(m, cfg, policy)
    ctrl.reset(d)
    cmd = Command(ctrl.cmd_limits, cfg["cmd_step"], args.cmd if args.cmd else cfg["cmd_init"],
                  cfg.get("min_walk_speed", 0.0))
    print(f"[sim] model {os.path.relpath(cfg['xml_path'], HERE)} | policy {os.path.relpath(cfg['policy_path'], HERE)} "
          f"| {backend} | mujoco {mujoco.__version__} | {ctrl.num_actions} joints @ {1 / (ctrl.decimation * m.opt.timestep):.0f} Hz")
    lo, hi = ctrl.cmd_limits
    print(f"[sim] command limits vx [{lo[0]:+.2f}, {hi[0]:+.2f}]  vy [{lo[1]:+.2f}, {hi[1]:+.2f}]  yaw [{lo[2]:+.2f}, {hi[2]:+.2f}]"
          + (f" | stand {ctrl.stand_time:.1f} s before the policy starts" if ctrl.stand_time > 0 else ""))

    arm = None
    if not args.no_arm:
        from upper_body import ArmLayer
        try:
            arm = ArmLayer(m, ctrl.rest_pose(), gesture_file=args.gestures, hand=args.hand,
                           ramp_time=cfg.get("arm_ramp_time", 0.6), max_rate=cfg.get("arm_max_rate", 2.5))
            ctrl.attach_arm(arm, gravity_comp=cfg.get("arm_gravity_comp", True))
            print(f"[arm] gestures: {', '.join(arm.gestures)} | targets: {', '.join(arm.targets) or '-'} "
                  f"| hand: {args.hand}")
        except ValueError as e:
            print(f"[arm] disabled: {e}")
    interactive = not args.headless and not args.no_console
    console = Console(cmd, arm, args.script, interactive=interactive)
    if interactive:
        print("[console] type commands here (help, list, point red, wave_right, release, walk 0.4 0 0, stop)")

    if args.headless:
        sys.exit(run_headless(m, d, ctrl, cmd, args.duration or 10.0, console))
    if not args.gamepad:
        print("[keys] click the viewer window first | Up/Down: vx  Left/Right: yaw  , . : vy  Home: stop  Backspace: reset")
    if cmd.min_walk > 0:
        print(f"[keys] this policy only leans below {cmd.min_walk:.1f} m/s, so the first Up/Down press jumps to "
              f"+-{cmd.min_walk:.1f}; turning works only while walking")
    gamepad = Gamepad(args.gamepad_index, args.gamepad_yaw_axis) if args.gamepad else None
    run_viewer(m, d, ctrl, cmd, gamepad, args.duration, console)


if __name__ == "__main__":
    main()
