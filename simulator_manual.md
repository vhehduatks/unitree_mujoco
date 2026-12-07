# G1 시뮬레이터 사용설명서 (보행 정책 + 팔 제스처)

`simulate_python/rl_policy_sim.py`로 Unitree G1을 MuJoCo에서 걷게 하고, 팔로 제스처와 물체 가리키기를 하는 방법을 정리한 문서다.

- **한 프로그램으로 동작**: 물리 시뮬레이션, 보행 정책(PyTorch), 팔 제어가 한 프로세스 안에서 돈다.
- **DDS를 쓰지 않음**: 그래서 네이티브 Windows에서 바로 실행된다. macOS와 Linux에서도 된다.
- **기존 브리지와 별개**: DDS를 쓰는 `unitree_mujoco.py`와 SDK 스크립트(`unitree_sdk2_python/scripts/`)와는 연결되지 않는다. 그쪽은 `unitree_sdk2_python/unitree_g1_simulator.md`를 본다.

| 항목 | 내용 |
| --- | --- |
| 로봇 모델 | G1 29자유도: 다리 12, 허리 3, 팔 14(어깨 3 + 팔꿈치 1 + 손목 3, 양쪽). 손은 고정된 고무 손 |
| 보행 정책 | Unitree 공식 `unitree_rl_lab` "Unitree-G1-29dof-Velocity" (Apache-2.0) |
| 제어 주기 | 물리 500Hz, 정책과 팔 50Hz |
| 검증 환경 | Windows 11, Python 3.10, torch 2.14.1+cpu, mujoco 3.17.0 (2026-12-07) |

---

## 1. 설치

Anaconda Prompt 또는 PowerShell에서 실행한다.

```bat
conda create -y -n unitree -c conda-forge python=3.10 pip
conda activate unitree
pip install mujoco pygame pyyaml numpy
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install onnxruntime        :: 선택: .onnx 정책을 직접 쓸 때
```

- **CPU 버전이면 충분하다.** 정책이 작아서 CPU 버전 torch로 실시간보다 약 10~20배 빠르게 돈다.
- **SDK 설치는 필요 없다.** 이 시뮬레이터만 쓸 때는 `unitree_sdk2_python`이나 cyclonedds를 설치하지 않아도 된다.

## 2. 실행

```bat
cd unitree_mujoco\simulate_python
python rl_policy_sim.py                      :: 평지에서 보행
python rl_policy_sim.py --scene pointing     :: 가리킬 물체가 있는 장면
```

macOS에서는 `python` 대신 `mjpython`으로 실행한다.

시작하면 로봇이 무릎을 살짝 굽힌 기본 자세로 0.5초 서 있다가 정책이 제어를 넘겨받는다. 처음 명령은 0이라 그 자리에 서 있는다.

### 주요 옵션

| 옵션 | 설명 |
| --- | --- |
| `--scene pointing` | 물체 4개(빨강 공, 초록 상자, 파랑 캔, 노랑 패널)가 있는 장면 |
| `--cmd 0.5 0 0` | 처음 보행 명령 [전진 m/s, 옆 m/s, 회전 rad/s] |
| `--script "1:point red; 5:release"` | 시간(시뮬레이션 초)에 맞춰 명령 실행 |
| `--headless --duration 15` | 창 없이 빠르게 실행하고 결과 출력. 넘어지면 종료 코드 1 |
| `--gamepad` | 게임패드로 보행 조작 |
| `--gestures 파일.yaml` | 다른 제스처 파일 사용 |
| `--hand none` | 손 모듈 선택 (기본 `none` = 고무 손) |
| `--no-arm`, `--no-console` | 팔 기능을 끄거나, 터미널 명령 입력을 끔 |
| `--model 12dof` | 예전 12자유도 정책 (상체 고정, 팔 기능 없음) |

## 3. 걷기

### viewer 창 키 (창을 먼저 클릭)

| 키 | 동작 |
| --- | --- |
| `↑` / `↓` | 전진 / 후진 |
| `←` / `→` | 좌회전 / 우회전 (0.05 rad/s씩) |
| `,` / `.` | 왼쪽 / 오른쪽 옆걸음 |
| `Home` | 정지 |
| `Backspace` | 처음 상태로 리셋 |

숫자패드 `8 2 4 6 / 7 9 / 5`도 같은 역할을 한다. 지금 보내는 명령은 터미널에 `[cmd] vx=...`로 출력된다.

### 알아둘 점

- **느린 속도에서는 걷지 않는다.** 전진·옆 속도의 합이 약 0.25 m/s 미만이면 정책이 발을 떼지 않고 몸만 기울인다. 그래서 키를 처음 누르면 바로 0.3 m/s로 올라가고, 0.3에서 한 번 더 줄이면 0이 된다.
- **회전은 걸으면서만 된다.** 제자리 회전은 하지 않는다.
- **명령 범위**: 전진 -0.4~1.0 m/s, 옆 ±0.3 m/s, 회전 ±0.2 rad/s. 후진은 학습 범위가 -0.5까지지만, -0.5에서 넘어져서 -0.4로 제한했다.

## 4. 팔 제스처와 물체 가리키기

실물 G1의 `rt/arm_sdk`와 같은 구조다.
- **역할 분담**: 다리와 허리는 보행 정책이 계속 맡고, 팔 14관절만 제스처 목표로 덮어쓴다.
- **섞는 비율**: 0에서 1 사이 값으로 정책의 팔 동작과 섞는다. 실물에서 `motor_cmd[29].q`가 하는 역할과 같다.
- **부드러운 전환**: 제스처를 시작하면 비율이 0→1로, 해제하면 1→0으로 서서히 바뀌어 팔이 튀지 않는다.
- **걸으면서도 가능**: 제스처를 실행하는 중에도 걷기 조작이 그대로 된다.

### 명령 입력 방법

1. **터미널에 입력**: 시뮬레이터를 실행한 터미널에 명령을 치고 Enter를 누른다.
2. **스크립트로 실행**: `--script "시각:명령; 시각:명령"` 형식으로 시간에 맞춰 실행한다. 실험마다 같은 동작을 그대로 재현할 때 쓴다.

```bat
python rl_policy_sim.py --scene pointing --script "2:point red; 6:wave_right; 11:walk 0.4 0 0; 13:point yellow; 18:release; 19:stop"
```

### 명령 목록

| 명령 | 동작 |
| --- | --- |
| `help` | 명령 요약 |
| `list` | 제스처와 가리킬 대상 목록 |
| `point red` | 이름 붙은 물체를 가리킴. 물체가 있는 쪽 팔이 자동 선택된다 |
| `point green left` | 팔을 직접 지정 (`left` / `right`) |
| `point 2 1 1.5` | 월드 좌표 x y z(m)를 가리킴 |
| `wave_right` / `wave_left` | 손 흔들기. 끝나면 자동 해제 |
| `hands_up` | 두 팔을 옆으로 들어 올림(V자). `release`까지 유지 |
| `arms_out` | T자세. `release`까지 유지 |
| `offer` | 오른팔을 앞으로 내밀기(건네주기). `release`까지 유지 |
| `release` | 팔을 보행 정책에 돌려줌 |
| `status` | 현재 팔 상태. 가리키는 중이면 오차와 대상 방위각 |
| `walk 0.4 0 0` | 보행 명령 [전진, 옆, 회전] |
| `stop` | 보행 정지 |

### 가리키기 동작 방식

- **계산 방법**: 역기구학으로 팔을 대상 쪽으로 뻗고, 손의 긴 축이 대상을 향하게 한다.
- **따라가기**: 로봇이 걷거나 돌아도 1초에 50번 다시 계산해서 계속 대상을 가리킨다.
- **결과 확인**: `point` 명령 2.5초 뒤 상태가 자동으로 출력된다.
  ```
  arms: point w=1.00 red (left) error 0.6 deg, bearing +36 deg
  ```
  - `error`: 실제 손 방향과 대상 방향의 차이
  - `bearing`: 몸 기준 대상 방향 (0 = 정면, + = 왼쪽)
- **팔이 닿지 않을 때**: 대상이 몸 뒤쪽이면 `out of reach for this arm`이 붙는다.

### 검증 결과 (헤드리스)

| 상황 | 결과 |
| --- | --- |
| 서서 물체 4개를 차례로 가리킴 | 오차 0.3~0.9°, 넘어지거나 밀려나지 않음 |
| 모든 제스처: 서서, 0.5 m/s 전진 중, 0.3 m/s 후진 중 | 넘어지지 않음 |
| 0.4 m/s로 지나가며 옆 물체를 가리킴 | 오차 6~15°로 따라감 |

## 5. 직접 추가하기

### 새 제스처

`simulate_python/upper_body/gestures.yaml`을 편집한다.

1. `poses`에 자세를 추가한다. 움직일 관절만 적으면 되고, 나머지는 정책의 기본 팔 자세를 따른다.
2. `gestures`에 그 자세를 쓰는 제스처를 추가한다.

```yaml
poses:
  salute_right:
    right_shoulder_pitch: -1.2
    right_shoulder_roll: -1.0
    right_elbow: -0.6

gestures:
  salute:
    hold: true                      # release까지 유지 (없으면 마지막 자세 뒤 자동 해제)
    keyframes: [[1.2, salute_right]] # 1.2초 동안 지금 자세에서 salute_right로 이동
```

- **키프레임**: `[[시각, 자세], ...]` 형식이다. 지금 자세에서 첫 자세까지 첫 시각 동안 이동하고, 다음 자세로 차례로 이어진다. 손 흔들기처럼 두 자세를 번갈아 적으면 반복 동작이 된다.
- **관절 각도 방향** (단위 rad):

  | 관절 | 방향 |
  | --- | --- |
  | `shoulder_pitch` | 음수 = 팔을 앞·위로 (-1.5 수평, -2.8 머리 위) |
  | `shoulder_roll` | 왼팔 양수 / 오른팔 음수 = 옆으로 벌림 (±1.5 수평) |
  | `elbow` | 0 = 직각, 약 1.5 = 쭉 폄, 음수 = 더 굽힘 |
  | `wrist_roll/pitch/yaw` | 손목 방향 보정 |

- **시험**: 넘어지는지 먼저 창 없이 확인한다.
  ```bat
  python rl_policy_sim.py --headless --duration 8 --script "1:salute; 5:release"
  ```
  마지막 줄이 `OK`면 통과, `FELL`이면 넘어진 것이다.

### 새 가리킬 대상

장면 MJCF(`unitree_robots/g1/scene_29dof_pointing.xml` 참고)에 `target_<이름>` site를 넣으면 `point <이름>`으로 가리킬 수 있다.

```xml
<body name="cup" pos="1.0 0.5 0">
  <geom type="cylinder" size="0.04 0.06" pos="0 0 0.8" rgba="1 0.5 0 1"/>
  <site name="target_cup" pos="0 0 0.8" size="0.01"/>
</body>
```

새 장면은 `--xml 경로`로 연다.

### 손 (손가락) 추가

지금 모델은 고무 손이라 손목까지만 움직인다. 손가락 손(예: Dex3-1, 손마다 7관절)을 추가할 때는 다음 순서를 따른다.

1. 손 모델(관절과 액추에이터)을 MJCF에 추가한다.
2. `upper_body/hand.py`에서 `Hand`를 상속하고, `shapes`에 손 모양 이름별 관절 각도를 적는다. 예: `open`, `fist`, `point`
3. `@register_hand("dex3")`로 등록하고 `--hand dex3`로 실행한다.

제스처 파일에 이미 손 모양 요청이 들어 있다. 예를 들어 `point`는 `hand: {auto: point}`, `wave_right`는 `{right: open}`이다. 손 모듈을 추가하면 이 요청이 바로 적용된다.

## 6. 자가 점검

```bat
:: 보행: 측정 속도 약 0.48 m/s, OK
python rl_policy_sim.py --headless --duration 15 --cmd 0.5 0 0

:: 가리키기: 오차 약 1° 이하, OK
python rl_policy_sim.py --scene pointing --headless --duration 19 --script "1:point red; 4.5:point green; 8:point blue; 11.5:point yellow; 15:release"
```

## 7. 시뮬레이터에서만 쓰는 처리 (실물과 다를 수 있음)

`policies/g1_29dof/g1_29dof.yaml`에서 켜고 끌 수 있다. 시험 없이 끄지 않는다.

| 설정 | 내용 | 없을 때 |
| --- | --- | --- |
| `arm_mask_obs: true` | 팔을 덮어쓰는 동안 보행 정책에는 "자기가 내린 팔 동작"을 관측값으로 넣는다. 팔 무게 이동은 물리로 그대로 남는다 | 정책이 낯선 팔 자세에 반응해 발을 계속 움직이고 3 m 밀려난 뒤 넘어졌다 |
| `arm_gravity_comp: true` | 팔 관절에 중력 보상 토크를 더한다 | 팔 PD 게인(kp 40)이 낮아 가리키기 오차가 8~15° |
| `arm_max_rate: 2.5` | 팔 목표 속도 제한(rad/s). 해제할 때도 먼저 천천히 돌아간 뒤 비율을 낮춘다 | 두 팔을 동시에 빠르게 앞으로 들면 반동으로 넘어진다 (1.5초: 넘어짐, 4초: 안정) |
| `arm_ramp_time: 0.6` | 섞는 비율이 0↔1로 바뀌는 시간(초) | |

실물에서는 Unitree 내장 제어기가 다리를 맡으므로 반응이 다를 수 있다. 중력 보상을 실물에서 같은 방식으로 할 수 있는지(`rt/arm_sdk`의 `tau` 사용 등)는 아직 확인하지 않았다.

## 8. 문제 해결

| 증상 | 원인과 해결 |
| --- | --- |
| 몸만 기울고 걷지 않음 | 명령이 0.25 m/s 미만이다. 터미널의 `[cmd]`를 확인하고 `↑`를 누르거나 `walk 0.4 0 0`을 입력한다 |
| 키가 안 먹음 | viewer 창을 먼저 클릭한다. 숫자·문자 키는 MuJoCo viewer가 이미 쓰고 있어서 터미널 명령으로 대신한다 |
| 회전이 안 됨 | 제자리 회전은 불가능하다. 먼저 걷게 한 뒤 `←`/`→`를 누른다 |
| 터미널 명령이 반응 없음 | viewer 창이 아니라 실행한 터미널 창에 입력하고 Enter를 누른다 |
| `point` 오차가 큼 | 대상이 몸 뒤쪽이거나(`out of reach`) 아주 가깝다. 몸을 돌리거나 반대쪽 팔로 지정한다 |
| 새 제스처에서 넘어짐 | 키프레임 시간을 늘린다. 두 팔을 동시에 앞으로 크게 움직이는 동작에서 특히 넘어지기 쉽다 |
| `[arm] disabled` | `--model 12dof`는 팔이 고정된 모델이라 팔 기능이 없다. 29자유도 모델로 실행한다 |
| `--policy ...onnx`에서 오류 | `pip install onnxruntime` |

## 9. 파일 구성

| 파일 | 내용 |
| --- | --- |
| `simulate_python/rl_policy_sim.py` | 실행 스크립트: 보행 정책 실행, 키·게임패드·터미널 명령 처리 |
| `simulate_python/policies/g1_29dof/` | 29자유도 정책(`policy.pt`, 원본 `policy.onnx`), 공식 `deploy.yaml`, 실행 설정 `g1_29dof.yaml`, 라이선스 |
| `simulate_python/policies/g1/` | 12자유도 정책 (unitree_rl_gym) |
| `simulate_python/upper_body/arm_layer.py` | 팔 제스처와 가리키기 관리, 정책 팔 동작과 섞기, 명령 처리 |
| `simulate_python/upper_body/pointing.py` | 가리키기 역기구학 |
| `simulate_python/upper_body/gestures.yaml` | 제스처 정의 |
| `simulate_python/upper_body/hand.py` | 손 모듈 자리 (현재는 `none`) |
| `simulate_python/tools/onnx_to_torchscript.py` | ONNX 정책을 PyTorch 형식으로 변환하고 결과 비교 |
| `unitree_robots/g1/scene_29dof_pointing.xml` | 가리키기용 장면 |
| `unitree_robots/g1/scene_12dof.xml`, `g1_12dof.xml` | 12자유도 모델과 장면 |
