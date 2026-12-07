"""Upper-body layer: arm gestures and pointing on top of the walking policy, like rt/arm_sdk on the G1.

On the real robot, rt/arm_sdk carries arm (and waist) targets while the built-in controller keeps
walking and balancing, and motor_cmd[29].q is a 0..1 weight that blends the SDK targets with the
controller's own arm motion. This layer reproduces that in simulation:

    arm target = (1 - w) * policy target + w * gesture target      (14 arm joints, shoulder to wrist)

w ramps 0 -> 1 when a gesture starts and 1 -> 0 on release, and the gesture target moves at a limited
joint speed, so nothing snaps. Legs and waist always stay with the walking policy. The output is
joint-space (names + angles + weight), which is also what an rt/arm_sdk sender needs.

Commands (text, from the console or a script):
    list                         gestures and pointing targets
    <gesture>                    e.g. wave_right, hands_up, arms_out, offer
    point <target> [left|right]  aim at a named target (site "target_<name>") or "point x y z" (world, m)
    release | rest               hand the arms back to the walking policy
"""
import os

import mujoco
import numpy as np
import yaml

from .hand import make_hand
from .pointing import ARM_JOINTS, PointingIK

HERE = os.path.dirname(os.path.abspath(__file__))
SIDES = ("left", "right")


def _smooth(x):
    return x * x * (3 - 2 * x)


class ArmLayer:
    def __init__(self, m, rest, gesture_file=None, hand="none", ramp_time=0.6, max_rate=2.5):
        """rest: {mujoco joint name: angle} for at least the 14 arm joints (the policy default pose)."""
        self.m = m
        self.names = [f"{s}_{j}_joint" for s in SIDES for j in ARM_JOINTS]
        missing = [n for n in self.names if n not in rest]
        if missing:
            raise ValueError(f"the walking policy does not drive the arms in this model "
                             f"({len(missing)} arm joints missing); use --model 29dof")
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.lo, self.hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
        self.rest = np.array([rest[n] for n in self.names])
        self.ramp_time, self.max_rate = float(ramp_time), float(max_rate)

        with open(gesture_file or os.path.join(HERE, "gestures.yaml"), "r", encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        self.poses = {k: self._pose(v or {}) for k, v in spec["poses"].items()}
        self.gestures = spec["gestures"]
        for g, gs in self.gestures.items():
            for _, p in gs.get("keyframes", []):
                if p not in self.poses:
                    raise ValueError(f"gesture '{g}' uses unknown pose '{p}'")

        self.ik = {s: PointingIK(m, s) for s in SIDES}
        self.hands = {s: make_hand(hand, m, s) for s in SIDES}
        self.targets = {}
        for i in range(m.nsite):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or ""
            if name.startswith("target_"):
                self.targets[name[len("target_"):]] = i
        self.reset()

    def _pose(self, joints):
        q = self.rest.copy()
        for k, v in joints.items():
            n = k if k.endswith("_joint") else k + "_joint"
            if n not in self.names:
                raise ValueError(f"unknown arm joint '{k}' in gestures file")
            q[self.names.index(n)] = v
        return np.clip(q, self.lo, self.hi)

    # ------------------------------------------------------------------ state
    def reset(self):
        self.weight, self.w_goal = 0.0, 0.0
        self.releasing = False
        self.q_cmd = self.rest.copy()
        self.active = None          # dict describing the running gesture
        self.t = 0.0
        for h in self.hands.values():
            h.command(None)

    @property
    def engaged(self):
        return self.weight > 0 or self.w_goal > 0

    # ------------------------------------------------------------------ commands
    def command(self, text, d):
        """Parse one text command. Returns a message for the console; raises ValueError on bad input."""
        words = text.strip().split()
        if not words:
            return ""
        verb = words[0].lower()
        if verb == "list":
            return ("gestures: " + ", ".join(self.gestures) + " | release"
                    + "\ntargets:  " + (", ".join(self.targets) or "(none in this scene: use point x y z)"))
        if verb in ("release", "rest"):
            self._release()
            return "release: arms back to the walking policy"
        if verb not in self.gestures:
            raise ValueError(f"unknown command '{verb}' (try: list)")
        g = self.gestures[verb]
        if g.get("type") == "point":
            return self._start_point(words[1:], d, g)
        self._engage(d)
        frames = [(float(t), self.poses[p]) for t, p in g["keyframes"]]
        self.active = dict(kind="keyframes", name=verb, frames=frames, start=self.t,
                           q0=self.q_cmd.copy(), hold=bool(g.get("hold", False)))
        self._hands(g.get("hand"), None)
        return f"{verb}" + (" (hold until release)" if self.active["hold"] else "")

    def _start_point(self, args, d, g):
        side = None
        if args and args[-1].lower() in SIDES:
            side = args.pop().lower()
        if len(args) == 3:
            target = np.array([float(a) for a in args])
            label = "(" + ", ".join(f"{v:.2f}" for v in target) + ")"
        elif len(args) == 1 and args[0] in self.targets:
            label = args[0]
            target = None
        else:
            raise ValueError("usage: point <target> [left|right]  or  point x y z [left|right]; "
                             f"targets: {', '.join(self.targets) or 'none'}")
        site = self.targets.get(label)
        pos = d.site_xpos[site].copy() if site is not None else target
        if side is None:  # arm on the target's side of the body
            local = d.xmat[1].reshape(3, 3).T @ (pos - d.xpos[1])
            side = "left" if local[1] >= 0 else "right"
        self._engage(d)
        if self.active and self.active["kind"] == "point" and self.active["side"] != side:
            self.q_cmd[self._idx(self.active["side"])] = self.rest[self._idx(self.active["side"])]
        self.active = dict(kind="point", name="point", side=side, label=label, site=site, target=target,
                           q_ik=None, err=None)
        self._hands(g.get("hand"), side)
        return f"point {label} with the {side} arm"

    def _engage(self, d):
        if not self.engaged:  # start from where the policy has the arms now: no jump
            self.q_cmd = d.qpos[self.qadr].copy()
        self.w_goal = 1.0
        self.releasing = False

    def _release(self):
        if self.engaged:
            self.releasing = True
        for h in self.hands.values():
            h.command(None)

    def _hands(self, spec, auto_side):
        for h in self.hands.values():
            h.command(None)
        for side, shape in (spec or {}).items():
            side = auto_side if side == "auto" else side
            if side in self.hands:
                self.hands[side].command(shape)

    def _idx(self, side):
        return slice(0, 7) if side == "left" else slice(7, 14)

    # ------------------------------------------------------------------ per control step
    def update(self, d, dt, policy_q=None):
        """Advance by dt (the policy period). policy_q: the walking policy's arm targets (self.names order)."""
        self.t += dt
        if self.releasing:
            # Move back to the policy's arm pose at the limited speed first, then fade the weight out
            # (fading over a big pose difference would swing the arms fast and can tip the robot).
            goal = self.rest if policy_q is None else policy_q
            step = self.max_rate * dt
            self.q_cmd = np.clip(self.q_cmd + np.clip(goal - self.q_cmd, -step, step), self.lo, self.hi)
            if np.max(np.abs(goal - self.q_cmd)) < 0.05:
                self.w_goal = 0.0
            self._ramp(dt)
            if self.weight == 0.0:
                self.releasing, self.active = False, None
            return
        a = self.active
        desired = self.q_cmd.copy()
        if a is not None and a["kind"] == "keyframes":
            tg = self.t - a["start"]
            prev_t, prev_q = 0.0, a["q0"]
            desired = a["frames"][-1][1].copy()
            for t_k, q_k in a["frames"]:
                if tg < t_k:
                    x = _smooth((tg - prev_t) / max(t_k - prev_t, 1e-6))
                    desired = prev_q + (q_k - prev_q) * x
                    break
                prev_t, prev_q = t_k, q_k
            if tg >= a["frames"][-1][0] and not a["hold"] and self.w_goal > 0:
                self._release()
        elif a is not None and a["kind"] == "point":
            pos = d.site_xpos[a["site"]] if a["site"] is not None else a["target"]
            ik, sl = self.ik[a["side"]], self._idx(a["side"])
            q_init = a["q_ik"] if a["q_ik"] is not None else None
            q, err = ik.solve(d.qpos, pos, q_init=q_init, iters=10 if q_init is not None else 40)
            if err > 5 and q_init is not None:  # warm start stuck (target moved a lot): retry from the seed
                q2, err2 = ik.solve(d.qpos, pos, iters=40)
                if err2 < err:
                    q = q2
            a["q_ik"] = q
            desired = self.q_cmd.copy()
            desired[sl] = a["q_ik"]
            other = self._idx("right" if a["side"] == "left" else "left")
            desired[other] = self.rest[other]

        step = self.max_rate * dt
        self.q_cmd = np.clip(self.q_cmd + np.clip(desired - self.q_cmd, -step, step), self.lo, self.hi)
        self._ramp(dt)

    def _ramp(self, dt):
        rate = dt / self.ramp_time
        self.weight = float(np.clip(self.weight + np.sign(self.w_goal - self.weight) * rate, 0.0, 1.0))
        if abs(self.weight - self.w_goal) < rate:
            self.weight = self.w_goal

    def blend(self, policy_q):
        """policy_q: policy arm targets in self.names order -> blended targets."""
        return (1.0 - self.weight) * policy_q + self.weight * self.q_cmd

    def hand_targets(self):
        out = {}
        for h in self.hands.values():
            out.update(h.targets())
        return out

    def status(self, d):
        """One-line status; for pointing, the measured error of the live robot's hand."""
        a = self.active
        if a is None:
            return "arms: walking policy"
        s = f"arms: {a['name']} w={self.weight:.2f}"
        if a["kind"] == "point":
            pos = d.site_xpos[a["site"]] if a["site"] is not None else a["target"]
            ik = self.ik[a["side"]]
            err = ik.error_deg(d, pos)   # live MjData: what the robot actually does
            a["err"] = err
            local = d.xmat[1].reshape(3, 3).T @ (np.asarray(pos) - d.xpos[1])
            bearing = np.degrees(np.arctan2(local[1], local[0]))   # 0 = straight ahead, + = left
            s += f" {a['label']} ({a['side']}) error {err:.1f} deg, bearing {bearing:+.0f} deg"
            if a["q_ik"] is not None:
                _, best = ik.solve(d.qpos, pos, q_init=a["q_ik"], iters=40)
                if best > 10:
                    s += f" (out of reach for this arm: best {best:.0f} deg)"
        return s
