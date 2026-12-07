# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Context

Fork (`vhehduatks/unitree_mujoco`) of Unitree's MuJoCo simulator. It speaks the Unitree SDK2 DDS protocol, so controllers written for the real robot run unchanged against it. Active work is on branch `g1-dev-env`, which configures `simulate_python` for the **G1** (29 DoF, `unitree_hg`) and adds a mock sport service. The SDK lives in the sibling repo `../unitree_sdk2_python` (also on `g1-dev-env`). Its G1 docs (Korean; `unitree_g1_simulator.md`, `unitree_g1_windows_setup.md`) are the detailed reference for this simulator.

- `simulate_python/`: Python simulator, the one used for G1 work.
- `simulate/`: C++ simulator (recommended upstream, but it builds on Linux only).
- `unitree_robots/<robot>/`: MJCF models and scenes.
- `terrain_tool/`: writes stairs, rough ground and heightmaps into a scene XML.
- `example/`: sim-to-real stand examples (C++/Python/ROS2, Go2).

Only low-level messages are simulated. High-level RPC clients (`LocoClient`, `G1ArmActionClient`, `AudioClient`, `MotionSwitcherClient`) timing out is expected and not a bug. The exception is `mock_sport_service.py`, which fakes the posture part of `LocoClient`.

## Platform setup

Common: conda env `unitree`, Python 3.10, `pip install -e ../unitree_sdk2_python` (it needs the SDK's `g1-dev-env` timerfd fallback on non-Linux), and `pip install mujoco pygame`.

### macOS (the platform the docs were verified on)
- Launch the viewer with **`mjpython ./unitree_mujoco.py`**. Plain `python` can't open `mujoco.viewer.launch_passive`.
- Loopback is `lo0`. The committed `simulate_python/config.py` has `INTERFACE = "lo0"`.
- A `go2w` `terrain.STL`/`terrain.stl` case-collision warning on clone is harmless.

### Windows
On this machine the conda env `unitree` (Python 3.10, CPU torch, mujoco, pygame, SDK editable) exists at `C:\Users\user\anaconda3\envs\unitree`. The **PyTorch walking policy** (`rl_policy_sim.py`, see Architecture) is verified on native Windows. The DDS-based simulator workflow below is not yet verified on Windows.
- **WSL2 + Ubuntu 22.04 (recommended)**, which needs Windows 11/WSLg for the viewer window:
  - Launch with `python ./unitree_mujoco.py`.
  - **Change `config.py` to `INTERFACE = "lo"` locally and don't commit it** (the branch default is macOS).
  - Clone under `~/unitree_ws`, not `/mnt/c`.
  - Install `libglfw3-dev libgl1-mesa-dri mesa-utils`. If rendering is broken, run `export LIBGL_ALWAYS_SOFTWARE=1`.
  - Keep `USE_JOYSTICK = 0` (a gamepad in WSL needs usbipd).
- **Native Windows (experimental):**
  - Launch with `python`.
  - There is no `lo` adapter, and the CycloneDDS interface naming is unverified.
  - The DDS log path `/tmp/cdds.LOG` in the SDK may need changing.
  - Allow Python through Windows Defender Firewall.
- The C++ simulator (`simulate/`) is Linux/WSL only.

When following macOS instructions on Windows/WSL, read `mjpython` as `python` and `lo0` as `lo`.

## Commands

G1 workflow: run each command in its own terminal, from `simulate_python/` (config paths are relative):
```bash
mjpython ./unitree_mujoco.py          # macOS; `python` on WSL/Linux/Windows
python test/test_unitree_sdk2_g1.py   # unitree_hg connection test; expect "OK: LowState received", acc z ~ 9.8; holds pose kp=40
python ./mock_sport_service.py        # optional fake G1 sport RPC; then use ../unitree_sdk2_python/scripts/01_posture.py lo0 ...
```
- Don't run `test_unitree_sdk2_g1.py` and `mock_sport_service.py` at the same time, because both publish `rt/lowcmd`.
- Use `python -u` for background runs, or output stays buffered.
- The upstream `test/test_unitree_sdk2.py` and C++ `./test` send `unitree_go` messages, so they only work for Go2-class robots.
- `test/gamepad_test.py` checks joystick mapping.

Posture sequence in sim, using the mock service:
1. `01_posture.py lo0 damp`
2. `lockstand` (the leg pose locks while the robot hangs)
3. press `8` in the viewer until both feet touch the floor (don't press `9`)
4. `start`

There is no balance controller, so keep the band attached.

C++ simulator (Linux/WSL):
- Deps: `libyaml-cpp-dev libspdlog-dev libboost-all-dev libglfw3-dev`, `unitree_sdk2` installed to `/opt/unitree_robotics`, and a MuJoCo release symlinked as `simulate/mujoco` (git-ignored).
- Build and run:
```bash
cd simulate && mkdir -p build && cd build && cmake .. && make -j4
./unitree_mujoco -r g1 -s scene_29dof.xml    # flags override config.yaml; -t: -1 auto, 0 unitree_go, 1 unitree_hg
./jstest                                     # find gamepad axis/button ids
```

## Architecture

### Bridge (`simulate_python/unitree_sdk2py_bridge.py`, C++ `simulate/src/unitree_sdk2_bridge.h`)
`unitree_mujoco.py` runs two threads, physics stepping at `SIMULATE_DT` and `viewer.sync()` at `VIEWER_DT`, sharing a lock. The bridge is a DDS participant on `DOMAIN_ID`/`INTERFACE`:
- subscribes `rt/lowcmd` and sets `ctrl[i] = tau + kp*(q - q_sens) + kd*(dq - dq_sens)`. The motor-driver PD loop is emulated here; the MJCF actuators are plain torque motors.
- publishes:
  - `rt/lowstate`: joint q/dq/tau_est and IMU quaternion/gyro/acc; **`rpy` is always 0**
  - `rt/sportmodestate`: a `unitree_go` type, even for G1; it stays published although the real robot stops it in low-level mode
  - `rt/wirelesscontroller`: from a pygame gamepad
- does not handle `rt/arm_sdk`.
- IDL choice: Python picks `unitree_hg` only when `config.ROBOT == "g1"` (extend that check for H1-2/H2/AS2/R1). C++ uses `param::ResolveIdlType` in `simulate/src/param.h`: auto selects hg for `as2` or when `nu > 20`, and it validates the motor limits.
- Elastic band (`ENABLE_ELASTIC_BAND`, attached to `torso_link` for g1/h1, otherwise `base_link`): key `9` toggles attach/release (releasing an unpowered robot drops it), `7` shortens/lifts and `8` lengthens/lowers by 0.1 m. On `g1-dev-env` the callback compares `ord("7")` etc., because mujoco ≥3 removed `mujoco.glfw`.

### Mock sport service (`simulate_python/mock_sport_service.py`)
- Uses `unitree_sdk2py.rpc.server.Server` to answer the G1 loco RPCs (`rt/api/sport/request|response`, IDs from `unitree_sdk2py/g1/loco/g1_loco_api.py`), and publishes interpolated joint-space PD targets on `rt/lowcmd` at 500 Hz.
- FSM states: 0 ZeroTorque (the start state), 1 Damp, 4 LockStand (`LOCK_STAND_ID`, assumed), 3 Sit, 500 Start (requires both feet in contact), 706 Squat↔Stand (requires a squat on the floor, knee > `SQUAT_KNEE`). 702 is always ignored. `SetStandHeight` changes the knee bend.
- Like the real robot, rejected requests return code 0 and leave the FSM unchanged.
- Contact and squat detection run kinematics on the same MJCF (foot below `FOOT_CONTACT_Z`).
- No balance. `SetVelocity`/`Move` are acknowledged but the robot doesn't walk. Arm and voice services are not mocked.

### RL walking policies (`simulate_python/rl_policy_sim.py`): no DDS, runs on native Windows
- Single process: physics at 500 Hz, policy at 50 Hz, PD torques computed in-script. It does not import `unitree_sdk2py`, so it doesn't interact with `unitree_mujoco.py`, `mock_sport_service.py` or the SDK scripts.
- `--model 29dof` (default): config `policies/g1_29dof/g1_29dof.yaml` (format `isaaclab`).
  - The policy is unitree_rl_lab's `Unitree-G1-29dof-Velocity` (Apache-2.0, `policies/g1_29dof/LICENSE`) on `scene_29dof.xml`.
  - `velocity/v0/exported/policy.onnx` and `params/deploy.yaml` are the official files, unchanged.
  - `policy.pt` is a TorchScript conversion made by `tools/onnx_to_torchscript.py` (max diff ~1e-5). The policy backend is picked by file extension: `.pt` uses torch, `.onnx` uses onnxruntime.
- `IsaacLabController` mirrors unitree_rl_lab `deploy/` (C++); everything is read from `deploy.yaml`:
  - `joint_ids_map[i]` = motor/actuator index of policy joint i.
  - `stiffness`/`damping` are in **motor** order; `default_joint_pos` and the action `scale`/`offset` are in **policy** order.
  - Observation terms are concatenated in yaml order, each with its own `history_length` buffer (oldest first; on reset every slot is filled with the current value). That gives 480 values: ang_vel×0.2, gravity, cmd, q_rel, dq×0.05 and last_action (raw output), each over 5 steps.
  - IMU values come from the `imu_quat`/`imu_gyro` sensors (pelvis site).
- Startup matters for 29dof. `init_default_pose: true` places the joints in the default pose, holds it for `stand_time` 0.5 s, then starts the policy. Ramping there from the straight-legged qpos0 while standing free (like the official FixStand, which runs on a gantry) makes the robot fall forward.
- Command limits come from `deploy.yaml` ranges, narrowed by the wrapper's `cmd_min` (backward capped at -0.4, because a jump to -0.5 fell).
- The 29dof policy only leans (no stepping) while |(vx, vy)| < ~0.25 and does not turn in place. `min_walk_speed: 0.3` makes `Command` jump keys 0 <-> ±0.3 and scale small gamepad inputs up to 0.3. If a viewer run "only tilts", check the printed `[cmd]` first.
- `--model 12dof`: config `policies/g1/g1.yaml` (format `rl_gym`).
  - The policy is unitree_rl_gym's `motion.pt` (BSD-3) on `g1_12dof.xml`/`scene_12dof.xml`: legs only, upper body welded, plus the mesh `torso_link_23dof_rev_1_0.STL`.
  - Observation (47): ang_vel×0.25, gravity, cmd×`cmd_scale`, q−default, dq×0.05, last action, and sin/cos of a 0.8 s gait phase.
  - It falls on the 29-DoF model.
- Commands:
  - `python rl_policy_sim.py [--model 12dof] [--cmd VX VY YAW] [--gamepad] [--device cuda] [--policy X.onnx]` (`mjpython` on macOS).
  - Self-check: `python rl_policy_sim.py --headless --duration 15 --cmd 0.5 0 0`. It prints commanded vs measured velocity and exits 1 if the pelvis drops below 0.5 m.
  - Baselines on Windows:
    - 29dof: 0.48 for a 0.5 command, 0.95 for 1.0, 0.24 for vy 0.3, -0.33 for -0.4, at ~20× real time.
    - 12dof: 0.48 for a 0.5 command.
- Viewer keys: arrows/numpad 8-2-4-6 for vx and yaw, `,`/`.` or numpad 7/9 for vy, Home/numpad 5 to stop. Avoid letter and digit keys, which the MuJoCo viewer already binds. A Backspace reset is detected by `d.time` going backwards; the controller then re-poses the robot and restarts.
- On Windows the script calls `timeBeginPeriod(1)`, because the default ~15.6 ms sleep tick breaks real-time pacing. Pacing is per 20 ms control period.
- Korean user docs: `simulator_manual.md` (this repo; the full user manual for `rl_policy_sim.py` — update it when commands, gestures or limits change) and `../unitree_sdk2_python/unitree_g1_windows_setup.md` section D (install/verification, D-6 arms).

### Arm / gesture layer (`simulate_python/upper_body/`, 29dof only)
- Mirrors `rt/arm_sdk`. `ArmLayer` outputs 14 arm joint targets (shoulder→wrist) plus a 0..1 weight, and `Controller.attach_arm` blends them over the policy's arm targets after every policy step. Legs and waist stay with the policy.
- Text commands come from `Console` in `rl_policy_sim.py`: a stdin thread in the viewer, or `--script "t:cmd; ..."` (sim time). Verbs: `walk`/`stop`/`help` are handled there; everything else goes to `ArmLayer.command` (`list`, gestures, `point <target|x y z> [left|right]`, `release`, `status`).
- Gestures are poses + keyframes in `upper_body/gestures.yaml`; joint sign conventions are in its header. `--scene pointing` loads `unitree_robots/g1/scene_29dof_pointing.xml`; sites named `target_<name>` become pointing targets.
- Pointing is `upper_body/pointing.py`: damped least-squares IK on a private MjData copy of the live state. It aims the hand's long axis, the x axis of `<side>_wrist_yaw_link` (tip offset 0.13 m), at the target, and re-solves every policy step with a warm start.
- Three choices were needed for stability and accuracy; keep them unless re-tested (all configurable in `g1_29dof.yaml`):
  - `arm_mask_obs`: while the arms are overridden, the policy observes its own commanded arm motion. Without it, the robot drifts/steps and falls.
  - `arm_gravity_comp`: weight × `qfrc_bias` feed-forward on the arm joints. Without it pointing error is 8–15° (arm kp 40); with it, under 1°.
  - `arm_max_rate` 2.5 rad/s plus a staged release (rate-limited back to the policy pose, then fade). Raising both arms forward quickly tips the robot over, so `hands_up` raises them out to the sides.
- Hands: `upper_body/hand.py` is the plug-in point (`@register_hand`, `--hand`). The default `none` matches the rubber-hand MJCF. A hand's joint targets drive the non-policy actuators through `Controller.hold`.
- Regression: `python rl_policy_sim.py --scene pointing --headless --duration 19 --script "1:point red; 4.5:point green; 8:point blue; 11.5:point yellow; 15:release"` should report ~1° errors and `OK`.

### MJCF conventions (`unitree_robots/<robot>/`)
- Actuator order == real-robot motor index. G1 (`g1/g1_joint_index_dds.md`): 0–5 left leg, 6–11 right leg, 12–14 waist, 15–21 left arm, 22–28 right arm.
- The `<sensor>` block must start with `nu` jointpos, `nu` jointvel and `nu` jointactuatorfrc sensors, in that order. The bridge indexes `sensordata[i]`, `[i+nu]` and `[i+2nu]`. Named IMU sensors (`imu_quat`, …) and `frame_pos`/`frame_vel` follow.
- Each robot dir has a model XML and `scene*.xml` wrappers. G1 `scene.xml` → `g1_29dof.xml`; the 23-DoF model uses `scene_23dof.xml`. Python sets `ROBOT_SCENE` in `config.py`; C++ uses `-s`.

### Sim-to-real convention
Simulator = domain 1 on loopback (`lo0` macOS / `lo` Linux-WSL); real robot = domain 0 on the robot NIC. Keep the sim on a non-zero domain so it never collides with a real robot. The `example/` programs pick between the two by whether a NIC argument is given.
