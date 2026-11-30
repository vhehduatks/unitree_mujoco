"""Mock of the G1 'sport' (locomotion) RPC service for unitree_mujoco.

The real G1 runs a closed-source locomotion service on PC1; unitree_mujoco only
simulates motors/sensors, so LocoClient calls time out in simulation. This
process answers the same RPCs (rt/api/sport/request -> response) and turns FSM
changes into joint-space PD targets on rt/lowcmd, so posture scripts such as
scripts/01_posture.py and scripts/diag_fsm.py can be exercised against the sim.

What it simulates
  - FSM 0 ZeroTorque, 1 Damp, 4 LockStand (assumed id), 3 Sit, 500 Start,
    706 Squat2StandUp / StandUp2Squat, 702 Lie2StandUp (rejected; not simulated)
  - transition rules that mimic the real robot (e.g. 706 is ignored unless the
    robot is squatting with feet on the floor; 500 needs foot contact). Rejected
    requests still return code 0, like the real robot; the FSM simply stays.
  - SetStandHeight (high/low) changes the knee bend of the standing pose
What it does NOT simulate
  - balance: every posture is a joint PD hold, so keep the elastic band attached
  - walking: SetVelocity / Move is acknowledged but the robot does not walk
  - arm actions and audio (other services)

Run (with the simulator already running):
  mjpython ./unitree_mujoco.py          # terminal 1   (python on Linux)
  python ./mock_sport_service.py        # terminal 2
  cd <sdk>/scripts && python 01_posture.py lo0 --domain 1 damp   # terminal 3
"""
import json
import math
import threading
import time

import mujoco
import numpy as np

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.rpc.server import Server
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.g1.loco.g1_loco_api import (
    LOCO_SERVICE_NAME, LOCO_API_VERSION,
    ROBOT_API_ID_LOCO_GET_FSM_ID, ROBOT_API_ID_LOCO_GET_FSM_MODE, ROBOT_API_ID_LOCO_GET_BALANCE_MODE,
    ROBOT_API_ID_LOCO_GET_SWING_HEIGHT, ROBOT_API_ID_LOCO_GET_STAND_HEIGHT, ROBOT_API_ID_LOCO_GET_PHASE,
    ROBOT_API_ID_LOCO_SET_FSM_ID, ROBOT_API_ID_LOCO_SET_BALANCE_MODE, ROBOT_API_ID_LOCO_SET_SWING_HEIGHT,
    ROBOT_API_ID_LOCO_SET_STAND_HEIGHT, ROBOT_API_ID_LOCO_SET_VELOCITY, ROBOT_API_ID_LOCO_SET_ARM_TASK,
    ROBOT_API_ID_LOCO_SET_SPEED_MODE, ROBOT_API_ID_LOCO_SWITCH_TO_USER_CTRL, ROBOT_API_ID_LOCO_SWITCH_TO_INTERNAL_CTRL,
)

import config

NUM_MOTOR = 29
CONTROL_DT = 0.002          # 500 Hz
LOCK_STAND_ID = 4           # assumed (H2/R1 use 4); change if the real robot differs
FOOT_CONTACT_Z = 0.015      # m: lowest foot point below this -> touching the floor
SQUAT_KNEE = 1.2            # rad: mean knee angle above this -> squatting
LYING_UP_Z = 0.5            # pelvis z-axis vertical component below this -> lying

# ---- joint-space poses (29 DoF, unitree_hg order) ---------------------------------
def _pose(hip, knee, ankle, sh_pitch=0.2, sh_roll=0.2, elbow=0.3):
    q = np.zeros(NUM_MOTOR)
    for o in (0, 6):                                   # left / right leg
        q[o + 0], q[o + 3], q[o + 4] = hip, knee, ankle
    q[15], q[16], q[18] = sh_pitch, sh_roll, elbow     # left arm
    q[22], q[23], q[25] = sh_pitch, -sh_roll, elbow    # right arm
    return q

STAND = {"normal": _pose(-0.1, 0.3, -0.2), "high": _pose(-0.05, 0.15, -0.1), "low": _pose(-0.35, 0.8, -0.45)}
SQUAT = _pose(-1.2, 2.05, -0.85, sh_pitch=0.6, elbow=0.6)
SIT = _pose(-1.4, 1.4, 0.0, sh_pitch=0.3, elbow=0.6)

KP = np.array([100, 100, 100, 150, 40, 40] * 2 + [100, 50, 50] + [40, 40, 40, 40, 10, 10, 10] * 2, dtype=float)
KD = np.array([2.5, 2.5, 2.5, 4, 2, 2] * 2 + [2.5, 2, 2] + [1, 1, 1, 1, 0.5, 0.5, 0.5] * 2, dtype=float)
DAMP_KD = np.array([3.0] * 12 + [3.0] * 3 + [1.0] * 14)


class RobotView:
    """Latest robot state + foot-contact / posture classification via MuJoCo kinematics."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(config.ROBOT_SCENE)
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]] for i in range(NUM_MOTOR)]
        bodies = [b for b in range(self.model.nbody) if "ankle_roll" in self.model.body(b).name]
        self.foot_geoms = [g for g in range(self.model.ngeom)
                           if self.model.geom_bodyid[g] in bodies
                           and self.model.geom_contype[g] + self.model.geom_conaffinity[g] > 0]
        self.low = None
        self.pos = None
        self.lock = threading.Lock()

    def on_low(self, msg: LowState_):
        with self.lock:
            self.low = msg

    def on_high(self, msg: SportModeState_):
        with self.lock:
            self.pos = list(msg.position)

    def q(self):
        with self.lock:
            return None if self.low is None else np.array([self.low.motor_state[i].q for i in range(NUM_MOTOR)])

    def classify(self):
        """Return dict(contact, squatting, lying, foot_z)."""
        with self.lock:
            if self.low is None or self.pos is None:
                return {"contact": False, "squatting": False, "lying": False, "foot_z": None}
            quat = list(self.low.imu_state.quaternion)
            q = [self.low.motor_state[i].q for i in range(NUM_MOTOR)]
            pos = list(self.pos)
        d = self.data
        d.qpos[:3], d.qpos[3:7] = pos, quat
        for i, a in enumerate(self.qadr):
            d.qpos[a] = q[i]
        mujoco.mj_kinematics(self.model, d)
        foot_z = min(d.geom_xpos[g][2] - self.model.geom_size[g][0] for g in self.foot_geoms)
        w, x, y, _ = quat
        up_z = 1.0 - 2.0 * (x * x + y * y)               # pelvis z-axis . world z
        contact = foot_z < FOOT_CONTACT_Z
        return {"contact": bool(contact), "squatting": bool(contact and (q[3] + q[9]) / 2 > SQUAT_KNEE),
                "lying": bool(up_z < LYING_UP_Z), "foot_z": round(float(foot_z), 3)}


class MockSportService(Server):
    def __init__(self, view: RobotView):
        super().__init__(LOCO_SERVICE_NAME)
        self.view = view
        self.fsm = 0
        self.posture = "limp"            # limp | stand | squat | sit
        self.stand_height = "normal"
        self.mode = "zero"               # zero | damp | pd
        self.q_from = self.q_to = None
        self.t0, self.dur = 0.0, 0.0
        self.lock = threading.Lock()
        self.last_vel_log = 0.0

    # ---------------- RPC ----------------
    def Init(self):
        self._SetApiVersion(LOCO_API_VERSION)
        ok = lambda p: (0, "")
        for api in (ROBOT_API_ID_LOCO_SET_BALANCE_MODE, ROBOT_API_ID_LOCO_SET_SWING_HEIGHT,
                    ROBOT_API_ID_LOCO_SET_ARM_TASK, ROBOT_API_ID_LOCO_SET_SPEED_MODE,
                    ROBOT_API_ID_LOCO_SWITCH_TO_USER_CTRL, ROBOT_API_ID_LOCO_SWITCH_TO_INTERNAL_CTRL):
            self._RegistHandler(api, ok, False)
        zero = lambda p: (0, json.dumps({"data": 0}))
        for api in (ROBOT_API_ID_LOCO_GET_FSM_MODE, ROBOT_API_ID_LOCO_GET_BALANCE_MODE,
                    ROBOT_API_ID_LOCO_GET_SWING_HEIGHT, ROBOT_API_ID_LOCO_GET_PHASE):
            self._RegistHandler(api, zero, False)
        self._RegistHandler(ROBOT_API_ID_LOCO_GET_FSM_ID, lambda p: (0, json.dumps({"data": self.fsm})), False)
        self._RegistHandler(ROBOT_API_ID_LOCO_GET_STAND_HEIGHT,
                            lambda p: (0, json.dumps({"data": self.stand_height})), False)
        self._RegistHandler(ROBOT_API_ID_LOCO_SET_FSM_ID, self.on_set_fsm, False)
        self._RegistHandler(ROBOT_API_ID_LOCO_SET_STAND_HEIGHT, self.on_set_height, False)
        self._RegistHandler(ROBOT_API_ID_LOCO_SET_VELOCITY, self.on_set_velocity, False)

    def on_set_fsm(self, parameter: str):
        target = int(json.loads(parameter)["data"])
        s = self.view.classify()
        with self.lock:
            before = self.fsm
            ok, why = self.transition(target, s)
        print(f"[mock] SetFsmId({target}) FSM {before} -> {self.fsm}: "
              f"{'ACCEPTED' if ok else 'IGNORED (' + why + ')'}  state={s}")
        return 0, ""                      # real robot also answers 0 when it ignores a request

    def on_set_height(self, parameter: str):
        v = json.loads(parameter)["data"]
        with self.lock:
            self.stand_height = "high" if v > 1.0 else "low" if v <= 0 else "normal"
            if self.posture == "stand" and self.mode == "pd":
                self.move_to(STAND[self.stand_height], 1.0)
        print(f"[mock] SetStandHeight -> {self.stand_height}")
        return 0, ""

    def on_set_velocity(self, parameter: str):
        if time.time() - self.last_vel_log > 1.0:
            v = json.loads(parameter).get("velocity")
            print(f"[mock] SetVelocity {v}: acknowledged, walking is NOT simulated")
            self.last_vel_log = time.time()
        return 0, ""

    # ---------------- FSM rules ----------------
    def transition(self, target, s):
        standing = self.posture == "stand" and self.mode == "pd"
        if target == 0:
            self.fsm, self.mode, self.posture = 0, "zero", "limp"
        elif target == 1:
            self.fsm, self.mode, self.posture = 1, "damp", "limp"
        elif target == LOCK_STAND_ID:
            if self.fsm not in (0, 1):
                return False, "lock stand only from damp/zero torque"
            self.fsm, self.posture = target, "stand"
            self.move_to(STAND[self.stand_height], 2.0)
        elif target == 500:
            if not (standing or self.fsm == 500):
                return False, "Start needs a standing posture (lock stand / stand up first)"
            if not s["contact"]:
                return False, "Start needs both feet on the floor (lower the band with key 8)"
            self.fsm = 500
            print("[mock] NOTE: balance is not simulated -> keep the elastic band attached")
        elif target == 706:
            if self.fsm in (0, 1):
                if not s["squatting"]:
                    return False, "Squat2StandUp needs the robot squatting with feet on the floor"
                self.fsm, self.posture = 706, "stand"
                self.move_to(STAND[self.stand_height], 3.0)
            elif standing:
                self.fsm, self.posture = 706, "squat"
                self.move_to(SQUAT, 2.5)
            elif self.posture == "squat":
                self.fsm, self.posture = 706, "stand"
                self.move_to(STAND[self.stand_height], 3.0)
            else:
                return False, f"706 not allowed from FSM {self.fsm}"
        elif target == 3:
            if not standing:
                return False, "Sit needs a standing posture"
            self.fsm, self.posture = 3, "sit"
            self.move_to(SIT, 2.5)
        elif target == 702:
            return False, ("not lying on the back" if not s["lying"] else "Lie2StandUp is not simulated")
        else:
            return False, f"unknown FSM id {target}"
        return True, ""

    def move_to(self, q_goal, duration):
        q_now = self.view.q()
        self.q_from = q_now if q_now is not None else q_goal.copy()
        self.q_to, self.t0, self.dur, self.mode = q_goal.copy(), time.time(), duration, "pd"

    # ---------------- control loop ----------------
    def command(self, cmd):
        with self.lock:
            mode = self.mode
            if mode == "pd":
                a = min(1.0, (time.time() - self.t0) / self.dur) if self.dur > 0 else 1.0
                a = 0.5 - 0.5 * math.cos(math.pi * a)          # smooth start/stop
                q_des = self.q_from + (self.q_to - self.q_from) * a
        for i in range(NUM_MOTOR):
            m = cmd.motor_cmd[i]
            m.mode, m.dq, m.tau = 1, 0.0, 0.0
            if mode == "pd":
                m.q, m.kp, m.kd = float(q_des[i]), float(KP[i]), float(KD[i])
            else:
                m.q, m.kp, m.kd = 0.0, 0.0, float(DAMP_KD[i]) if mode == "damp" else 0.0


def main():
    iface = config.INTERFACE
    ChannelFactoryInitialize(config.DOMAIN_ID, iface)
    view = RobotView()
    ChannelSubscriber("rt/lowstate", LowState_).Init(view.on_low, 10)
    ChannelSubscriber("rt/sportmodestate", SportModeState_).Init(view.on_high, 10)

    svc = MockSportService(view)
    svc.Init()
    svc.Start()
    print(f"[mock] sport service up on domain {config.DOMAIN_ID} / {iface}. FSM=0 (zero torque). "
          f"lock stand id={LOCK_STAND_ID}. Ctrl+C to quit.")

    pub = ChannelPublisher("rt/lowcmd", LowCmd_); pub.Init()
    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()
    next_t = time.monotonic()
    try:
        while True:
            svc.command(cmd)
            cmd.crc = crc.Crc(cmd)
            pub.Write(cmd)
            next_t += CONTROL_DT
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        print("[mock] stopped")


if __name__ == "__main__":
    main()
