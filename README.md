# gta 6 driving experiments

just messing around trying to build a scuffed tesla fsd-style self-driving setup for gta 6 story mode on ps5.

everything runs externally on a windows pc: capture the chiaki-ng stream, run cv / pytorch models on a gtx 1660 super, and send steering/gas/brake back through a virtual xbox controller (vigembus). no mods, no memory reads, no hooks, just streamed pixels and ~300 ms of round-trip lag.

very much a wip (still breaks on weird intersections, dark lighting, and chaotic traffic), mostly using this to learn perception, control under latency, imitation learning, and closed-loop evals.

---

## demos

recorded live at 1.0x real-time straight off the ps5 stream:

### 1. end-to-end neural driving (stop-sign right turn + lane cruise)
`policy_v3.pt` steering + speed control straight from pixels with the 3d ground ribbon and oled speedo overlaid live.

<img src="data/demos/showcase/demo1_hero_right_turn.webp" width="100%" alt="neural v3 stop-sign right turn">

### 2. real-time emergency brake (56 -> 6 km/h)
crossing pickup cuts across our lane; yolo + cipo guardrail overrides throttle, hard-brakes before impact, then resumes cleanly.

<img src="data/demos/showcase/demo2_emergency_brake.webp" width="100%" alt="emergency t-bone brake">

### 3. cipo traffic guardrail (boxed in between suv & dump truck)
holds `STOP_HOLD` for the in-lane car while ignoring adjacent-lane traffic, then creeps forward once the lane opens.

<img src="data/demos/showcase/demo3_cipo_traffic.webp" width="100%" alt="cipo boxed in traffic stop and resume">

### 4. modular m4 baseline (yolop lanes + minimap `car_yaw`)
no neural driving policy here: 10 hz yolop drivable asphalt (green) + 2l orange lanes paired with minimap `car_yaw`.

<img src="data/demos/showcase/demo4_modular_yolop.webp" width="100%" alt="modular yolop lanes and car yaw">

### 5. offline vista closed-loop sim (`v1` off-road crash vs `v4` clean pass @ 300 ms lag)
ground-plane perspective warp + calibrated yaw physics + 300 ms lag queue to test steering drift offline without the ps5.

<img src="data/demos/showcase/demo5_vista_closed_loop.webp" width="100%" alt="vista closed-loop rollout comparison">

---

## how it roughly works

```mermaid
flowchart LR
    PS5["PS5 -> chiaki-ng (720p)"] --> CAP["capture.py (20 Hz)"]
    CAP --> GPS["minimap gps + car_yaw"]
    CAP --> YOLO["perception.py (YOLO11n FP16 + CIPO + VO speed)"]
    CAP --> ROAD["road.py (YOLOP 10 Hz) OR policy.py (MobileNetV3 FP16)"]
    GPS --> CTRL["controller.py + safety guardrail"]
    YOLO --> CTRL
    ROAD --> CTRL
    DS["DualSense override"] --> CTRL
    CTRL --> PAD["vgamepad / ViGEmBus -> PS5"]
```

- **modular stack (`drive_test.py fsd --profile standard`):** reads minimap cyan route + player arrow yaw (`car_yaw`), runs 10 hz yolop for drivable asphalt/lanes, estimates speed via radial optical flow, and uses yolo11n + a curved forward corridor (`cipo`) to brake. finished a 596 m multi-turn city route to `arrived`.
- **neural policy (`policy.py`, `train_policy.py`):** ~2M-param fp16 net (`MobileNetV3-Small` on 3 stacked frames + minimap cnn + gps FiLM gating) trained on ~45 min (54k frames) of my own city driving (~6-7 ms fp16). yolo + cipo stays active underneath as a hard emergency-braking guardrail.
- **offline data & eval tooling:**
  - `idm.py` + `ingest_video.py`: bi-directional inverse dynamics model (`-0.15s..+0.60s`, no gps) that infers controls from raw video at ~339 fps (`r = 0.87`, `97.8%` sharp-turn direction) so i can auto-label unrouted clips.
  - `sim_eval.py`: vista-style ground-plane warp + calibrated yaw physics + 300 ms lag queue to watch policies drift/crash offline.
  - `test_scenarios.py`: 28 pinned real gta frames/clips so bugfixes don't silently regress old edge cases.

---

## stuff i broke and learned

- **minimap rotates with the camera, not the car:** kept oversteering out of 90° turns because the chase cam lags ~50° behind the car. tracking the 12 px white arrow (`car_yaw`) fixed it; moving the right stick under 300 ms lag just caused oscillation.
- **speed-blind cloning stalls at empty turns:** `v2` froze at `0 km/h` at empty left turns because my driving clips coasted into bends with zero gas. adding a speed-blind `target_speed` head (`v3`) fixed it cleanly.
- **holding brake in gta = reverse:** added a `<= 3.5 km/h` speed cutoff so stopping behind traffic doesn't immediately reverse.
- **open-loop mae lies:** `v4` (cyan-line erasure for waypoint-free driving) crushed static no-waypoint mae, then under-committed live turns because erasing gps on 45 min of data diluted turn intent. currently running `v3` for routed city driving and `v4` for free-roam tests.

---

## rough numbers

ryzen 5 3600 · gtx 1660 super (6 gb) · wired ps5 stream (~295 ms median / 303 ms p90 lag).
held-out unseen episodes (8,603 frames) + vista closed-loop sim (10 unseen 15s turn clips @ 300 ms lag):

| checkpoint | change | fp16 ms | steer mae | wrong-way (gps>=35°) | no-wp mae | spd mae | vista closed-loop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `policy_v1` | basic concat baseline | 6.2 | 0.197 | 5.8% | 0.253 | -- | 10% (8.7s) |
| `policy_v2` | + FiLM gps + extra turns | 6.5 | 0.188 | 3.4% | 0.192 | -- | 30% (10.4s) |
| `policy_v3` | + ego speed & `target_speed` head | 6.8 | 0.192 | 9.3% | 0.223 | 15.5 km/h | 10% (7.9s) |
| `policy_v4` | + cyan erasure & free-roam aug | 6.8 | 0.202 | 3.2% | 0.193 | 13.7 km/h | 40% (9.5s) |
| `idm_v1` | future-peeking pixel -> control (no gps) | ~3 (batch) | **0.108** (`r=0.87`) | -- | -- | -- | -- |

---

## files

| file | what it does |
| --- | --- |
| `capture.py` / `gps_overlay.py` | grabs chiaki-ng (`dxcam`/`mss`), polls hotkeys, draws click-through win32 hud excluded from capture |
| `drive_test.py` / `controller.py` | 20 hz loop, minimap gps + `car_yaw`, debug view, modular fsd state machine |
| `perception.py` / `road.py` | yolo11n + curved cipo + vo speed, plus 10 hz yolop lanes/asphalt + 3d ground ribbon |
| `override.py` / `demo_recorder.py` | instant dualsense takeover + shadow clips; background 720p demo recorder (`hero`/`cipo`/`modular`/`neural`) |
| `record.py` / `policy.py` / `train_policy.py` | 20 hz hdf5 recorder + fp16 neural driving policy (`v1`-`v4`) + gpu trainer |
| `idm.py` / `ingest_video.py` | waypoint-free inverse dynamics model + raw mp4 auto-labeler |
| `sim_eval.py` / `benchmark_policy.py` / `test_scenarios.py` | vista closed-loop sim, held-out evals, and 28-case real-gta regression suite |

---

## setup & commands

windows 10/11 (python 3.13) + [ViGEmBus](https://github.com/nefarius/ViGEmBus/releases/tag/v1.22.0). keep chiaki-ng unobstructed; chase cam `height: high (3/3)`, follow speed `10`, follow delay `0`.

```powershell
python -m venv .venv
$env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = 'true'
.\.venv\Scripts\python.exe -m pip install h5py pygame-ce opencv-python dxcam mss vgamepad scipy
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install ultralytics
```

**hotkeys:** `F8` engage · `F7` (or DualSense steer/brake) release · `F9` record toggle · `F12` overlay toggle

```powershell
# read-only previews
.\.venv\Scripts\python.exe drive_test.py route
.\.venv\Scripts\python.exe drive_test.py detect --road

# closed-loop driving (starts in shadow mode; press F8 to engage)
.\.venv\Scripts\python.exe drive_test.py fsd --profile standard --demo-record modular
.\.venv\Scripts\python.exe drive_test.py fsd --policy data/models/policy_v3.pt --demo-record hero
.\.venv\Scripts\python.exe drive_test.py fsd --policy data/models/policy_v4.pt --demo-record neural

# record driving data (F9 start/stop, F10 discard last 5s)
.\.venv\Scripts\python.exe record.py --probe
.\.venv\Scripts\python.exe record.py --tag daytime_city

# train & evaluate
.\.venv\Scripts\python.exe train_policy.py --arch v3 --out data/models/policy_v3.pt
.\.venv\Scripts\python.exe idm.py --out data/models/idm_v1.pt
.\.venv\Scripts\python.exe ingest_video.py path\to\raw_driving.mp4 --lead-ticks 3
.\.venv\Scripts\python.exe benchmark_policy.py
.\.venv\Scripts\python.exe sim_eval.py --delay-ms 300 --clip-s 15
.\.venv\Scripts\python.exe test_scenarios.py --policy data/models/policy_v3.pt
```
