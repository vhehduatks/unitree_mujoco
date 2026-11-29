"""G1 low-level connection test for unitree_mujoco (unitree_hg IDL).

Sends a gentle PD hold (kp small, kd damping) to all 29 joints at their
current position and prints IMU / joint state. Run while the simulator is up.
Usage: python test/test_unitree_sdk2_g1.py [interface]   (default: lo0 on macOS)
"""
import sys
import time
import platform

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

G1_NUM_MOTOR = 29
state = {}


def low_state_handler(msg: LowState_):
    state["msg"] = msg


if __name__ == "__main__":
    iface = sys.argv[1] if len(sys.argv) > 1 else ("lo0" if platform.system() == "Darwin" else "lo")
    ChannelFactoryInitialize(1, iface)

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(low_state_handler, 10)
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    crc = CRC()

    print(f"Waiting for rt/lowstate on domain 1 / {iface} ...")
    t0 = time.time()
    while "msg" not in state:
        if time.time() - t0 > 5:
            sys.exit("FAIL: no LowState received. Is the simulator (ROBOT='g1') running?")
        time.sleep(0.05)
    q_hold = [state["msg"].motor_state[i].q for i in range(G1_NUM_MOTOR)]
    print("OK: LowState received")

    cmd = unitree_hg_msg_dds__LowCmd_()
    cmd.mode_pr = 0          # PR (pitch/roll) ankle mode
    cmd.mode_machine = 0
    last_print = 0.0
    while True:
        for i in range(G1_NUM_MOTOR):
            m = cmd.motor_cmd[i]
            m.mode = 1
            m.q, m.dq, m.tau = q_hold[i], 0.0, 0.0
            m.kp, m.kd = 40.0, 1.0
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

        if time.time() - last_print > 1.0:
            s = state["msg"]
            print("quat:", [round(v, 3) for v in s.imu_state.quaternion], "acc:", [round(v, 2) for v in s.imu_state.accelerometer],
                  "| L_hip_pitch q:", round(s.motor_state[0].q, 3),
                  "| waist_yaw q:", round(s.motor_state[12].q, 3))
            last_print = time.time()
        time.sleep(0.002)
