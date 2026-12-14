# gta 6 driving prototype

## objective

build live, tesla fsd-inspired driving for gta 6 story mode.
detect and track vehicles from the live stream.
combine road, traffic, and gps cues to steer and brake.
slow, stop, or resume as the scene changes.
gps selects the route. perception can veto it.
stop if a vehicle blocks the planned path.
draw vehicle boxes, planned path, highlighted lead vehicle, and state cues directly over the game as detections update.
use only streamed pixels and virtual controller input.
keep the driver able to take over immediately.
support drive profiles from cautious to reckless once core driving is stable.

## platform and constraints

- ps5 streams to windows through chiaki-ng over wired ethernet.
- hardware: ryzen 5 3600, gtx 1660 super (6 gb), 32 gb ram.
- python 3.13, opencv, numpy, dxcam with mss fallback.
- pygame reads the dualsense. vgamepad and vigembus send xbox 360 input.
- keep scripts small. use pytorch first for perception.
- prefer fp16 inference at 16:9 inputs (e.g. 640×384) and shared multi-task models to stay within ~4.5 gb usable vram and the 50 ms tick budget.
- run heavier secondary heads (e.g. depth) at a lower rate if needed; keep local training compact or offload heavy training.
- add onnx or tensorrt only if profiling justifies it.
- treat ~300 ms stream latency as the main speed ceiling; use predictive lookahead and sightline-aware speed caps.
- keep the system external. avoid mods, memory reads, and chiaki-ng forks.
- use the readme for setup and commands. keep repo prose concise.
- comment every function/class and meaningful code chunks clearly (explain *what* and *why*, not trivial line-by-line noise) so the codebase stays easy to learn from.
- log every major improvement in `data/progress/LOG.md` with curated before/after visuals in `data/progress/` and an intriguing, concise before -> after summary ready for posts and the readme.
- use drive debug for live observation and test hotkeys.
- leave the chiaki-ng layout and unrelated windows alone.
- verify detections and intended decisions in manual first.
- enable controller output after checking signals on live gameplay.
- plan instant dualsense brake/steer override to disengage, optional throttle nudge without disengaging, and clear audio/hud state cues.

## current prototype

| file | responsibility |
| --- | --- |
| `capture.py` | capture chiaki-ng's visible client area and poll global hotkeys |
| `record.py` | sample physical input and cropped rgb frames at 20 hz |
| `drive_test.py` | live 20 hz fsd/manual runner, minimap gps + `car_yaw` tracker, session recorder, and drive debug |
| `gps_overlay.py` | draw click-through gps marks, vehicle boxes, and 3d ground ribbon excluded from screen capture |
| `perception.py` | yolo11n fp16 vehicle/pedestrian detector, iou tracker, gta-calibrated progressive cipo + nose guard, and radial vo speedometer |
| `road.py` | 10 hz yolop fp16 lane & drivable segmentation, live horizon `(vp_x, vp_y)`, two-regime expo path fusion, and calibrated 3d ground ribbon |
| `override.py` | instant dualsense steer/brake disengagement, optional throttle nudge, shadow-mode logger, and disengagement clips |
| `controller.py` | stateful longitudinal/lateral fsd controller (`cruise`, `follow`, `stop_hold`, `creep`, `nudge_l/r`, `arrived`, `hold`) |

- control loop: 20 hz target (~15–20 hz with yolo11n + 10 hz yolop fp16 within ~113 mb vram).
- f8 engages. f7 releases. f9 toggles manual recording. the command watchdog expires after 300 ms.
- `fsd --profile standard --record` runs closed-loop driving and auto-records engaged runs to `data/recordings/sessions/`.
- optimal gta 6 camera settings (no hood cam exists): chase cam `height: high (3/3)`, `horizontal/vertical follow speed: 10`, `follow delay: 0`.
- live baseline: 295 ms median, 303 ms p90 pause-menu response.
- m4 modular benchmark (`175525`): completed a full 596 m (77.7 s) multi-turn daytime city route to `arrived` (74% `2l` lane lock, 1.5 swings/min, 0 u-turn glitches).
- hard-won lessons (do not re-introduce):
  - never send closed-loop right-stick `cam_rx` under ~300 ms lag; it fights gta's built-in camera auto-follow and causes pilot-induced oscillation.
  - use read-only one-way `car_yaw` damping from the unobstructed minimap player arrow clamped to `[-74..+74 deg]` (avoids `±120 deg` triangle symmetry flips) so steering unwinds as soon as the car aligns with the street.
  - do not override gps/lane steering with `refine_steer_on_mask()`; shadows and straight-through overpasses pull it off turns.
  - keep `forward_corridor()` progressively curved to match gta's real turning arc plus the near-bumper nose guard; reuse yolo + cipo as the emergency braking guardrail under the neural policy.

## recording and evaluation

- current hdf5 episode fields: `frames`, `controls`, and `t`.
- frames are 200×66 rgb. controls are steer, throttle, and brake.
- timestamps use `perf_counter`. capture may repeat the latest frame.
- confirm with the user before changing the recording schema.
- settle the camera, car, crops, and daytime/clear conditions before collecting long sessions or generalizing to night/weather.
- plan a separate minimap crop before locking the schema.
- use held-out episodes. compare distance or time between interventions and phantom-brake rate in shadow mode.
- buffer and save short disengagement clips around manual takeovers for debugging and correction data.
- use gta footage to evaluate pretrained models before fine-tuning.
- if training steering or end-to-end policies, use manual corrections, test timestamp alignment, and record while playing via chiaki-ng (or explicitly offset capture delay).

## next milestones

1. [done] validate gps tracking through bends and junctions. detect waypoint arrival with clean stop/pull-over behavior.
2. [done] test pretrained yolo nano (fp16, ~640×384) with lightweight tracking. select closest in-path object (cipo) and track lead vehicles for braking.
3. [done] evaluate lightweight lane and drivable-area segmentation (yolop fp16 at 10 hz). add shadow-mode logging, dualsense override, and disengagement clips.
4. [done] combine route guidance, lane keeping, radial vo speed, `car_yaw` anti-oversteer, and rule-based longitudinal states (`cruise`, `follow`, `stop_hold`, `creep`, `nudge`) — verified on full multi-turn city route (`175525`, 596 m to `arrived`).
5. [optional / parallel] expand perception to traffic lights and pedestrians.
6. [next] train a compact navigation-conditioned end-to-end driving policy (frame history + minimap -> controls/trajectory) on clean daytime city human driving + dagger takeover recoveries, keeping yolo + progressive cipo as the emergency-braking guardrail; compare against the m4 modular baseline and later add reckless/style profiles.
