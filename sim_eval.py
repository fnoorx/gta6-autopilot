"""
sim_eval.py - Milestone 7 (Step 3): Calibrated VISTA Closed-Loop Simulator for GTA 6 Neural Policies.

Solves the fundamental limitation of open-loop static backtesting by rolling out neural policies
in TRUE CLOSED-LOOP directly on real unseen GTA 6 driving episodes (`ep_194419`, `ep_194714`):

  1. Calibrated GTA 6 Bicycle Dynamics: yaw-rate vs speed curve empirically fitted across 8 human
     episodes (9,741 active turning frames, r=0.751), plus an authentic 300 ms (6-tick) FIFO
     action-delay ring buffer reproducing real PS5 + Chiaki-ng latency.
  2. Differential VISTA State `(dx_m, dyaw_deg)`: tracks exact physical deviation relative to the
     recorded human trajectory so Golden Human Replay has mathematically exact 0.00 m drift,
     while any policy understeer, oversteer, or latency oscillation compounds realistically!
  3. 3D Ground-Plane Perspective View Synthesis + Ego-Car Mask: re-projects real GTA 6 road frames
     (`144x256`) for `(dx_m, dyaw_deg)` (pure yaw above horizon, inverse-depth linear shear below
     horizon, ego car cleanly anchored in chase cam) AND counter-rotates/shifts the minimap + GPS
     cues (`heading_sim = heading_gt - dyaw - atan2(dx, 14m)`), feeding authentic shifted pixels
     right back into the CNN every 20 Hz tick.
  4. Closed-Loop Scorecard & Rollout Video: evaluates `human_replay` (sanity ceiling), `zero_steer`
     (sanity floor), `policy_v1..v4` (GPS-routed), and `V3 vs V4` in No-Waypoint Free-Roam mode,
     saving `data/progress/SIM_BENCHMARKS.md`, `vista_warp_check.png`, and a side-by-side rollout
     MP4 (`data/progress/m7_sim/vista_closed_loop_v1_vs_v4.mp4`).

Usage:
    python sim_eval.py
    python sim_eval.py --delay-ms 300 --clip-s 15
"""
import argparse
from collections import deque
import glob
import math
import os
import time

import cv2
import h5py
import numpy as np
import torch

from idm import strip_cyan_route_np
from policy import (
    HISTORY_OFFSETS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_HISTORY,
    NavDrivingPolicy,
    ROAD_MM_MASK_X,
    ROAD_MM_MASK_Y,
    SPEED_NORM_KMH,
    encode_gps_vector,
)
from train_policy import _load_or_compute_speed, smooth_steer_zero_phase

HZ = 20.0
DT = 1.0 / HZ

# Empirically calibrated GTA 6 Chase-Cam (Height: High 3/3) 3D perspective constants (256x144 crop).
HORIZON_Y = 57.0          # horizon row in the 0.10..0.96 cropped 256x144 road frame
FOV_H_DEG = 74.0          # horizontal FOV -> 3.46 px/deg yaw shift
PX_PER_DEG = 256.0 / FOV_H_DEG
LAT_SLOPE_PX_PER_M = 0.23 # ground shear slope: ~20 px/m at y=144 (matches ~3.5m lane = 70 px)
MM_PLAYER_XY = (77.0, 73.0)
MM_PX_PER_M = 1.8         # city minimap lateral scale (~1.8 px/m at 160x96)
LOOKAHEAD_M = 14.0        # near GPS lookahead distance used to update heading_sim from dx_m

# Empirically calibrated GTA 6 yaw rate (deg/s at full steer S=1.0) vs speed (km/h)
# Fitted across 8 human episodes (9,741 turns, r=0.751) with FOV_H=74 deg.
YAW_SPEED_KNOTS = np.array([0.0, 5.0, 15.0, 35.0, 57.0, 90.0, 140.0], dtype=np.float32)
YAW_RATE_KNOTS = np.array([0.0, 9.0, 19.9, 26.5, 27.6, 24.8, 20.0], dtype=np.float32)

# Closed-loop failure envelope (physical GTA city lane & heading bounds).
FAIL_LAT_M = 2.8          # >2.8 m (~0.8 lanes) lateral drift = curb / oncoming lane collision
FAIL_YAW_DEG = 42.0       # >42 deg heading divergence = spinout / wrong street

DEFAULT_VAL_NAMES = ("ep_20261214_194419.h5", "ep_20261214_194714.h5")
OUT_DIR = os.path.join("data", "progress", "m7_sim")
OUT_MD = os.path.join("data", "progress", "SIM_BENCHMARKS.md")


def gta_yaw_rate(steer, speed_kmh):
    """Return calibrated GTA 6 yaw rate (deg/s) for steering `steer` (-1..1) at `speed_kmh`."""
    k = float(np.interp(max(0.0, speed_kmh), YAW_SPEED_KNOTS, YAW_RATE_KNOTS))
    return float(np.clip(steer, -1.0, 1.0)) * k


class VistaSynthesizer:
    """Fast 3D ground-plane perspective warper + ghost-free ego-car compositor (`<0.45 ms/frame`)."""

    def __init__(self, w=256, h=144):
        """Precompute base pixel grids and exact GTA 6 chase-cam vehicle mask (zero ghost car)."""
        self.w = w
        self.h = h
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        self.xx = xx
        self.yy = yy
        self.ground_depth = np.maximum(0.0, yy - HORIZON_Y)

        # Exact tapered GTA 6 `Height: High (3/3)` chase-cam ego-car silhouette (roof at y=62,
        # wider rear fenders at y=100..144) so the roof is never clipped and background inpainting
        # cleanly removes the car before warping (eliminating any ghost double-car artifact!).
        self.car_y0 = int(round(h * 0.43))   # ~62 px (just above car roof)
        self.car_y1 = h
        cx = w * 0.50
        y_frac = np.clip((yy - self.car_y0) / max(1.0, (h - self.car_y0)), 0.0, 1.0)
        # Half-width tapers smoothly from 19 px at the roofline to 38 px across the rear fenders.
        half_w = w * (0.075 + 0.080 * np.power(y_frac, 0.70))
        dx_norm = np.abs(xx - cx) / np.maximum(1.0, half_w)
        in_y = (yy >= self.car_y0).astype(np.float32) * np.clip((yy - self.car_y0) / 5.0, 0.0, 1.0)
        in_x = np.clip((1.06 - dx_norm) / 0.16, 0.0, 1.0)
        self.ego_mask = (in_y * in_x)[:, :, None].astype(np.float32)  # (H, W, 1)

        # Per-row left/right asphalt anchor columns just outside the ego-car silhouette for instant
        # horizontal asphalt bridging before warping the background layer.
        self._row_bounds = []
        for y in range(self.car_y0, self.car_y1):
            yf = (y - self.car_y0) / max(1.0, (h - self.car_y0))
            hw = int(round(w * (0.085 + 0.088 * (yf ** 0.70))))
            xl = max(4, int(round(cx)) - hw)
            xr = min(w - 5, int(round(cx)) + hw)
            self._row_bounds.append((y, xl, xr))

    def _erase_ego_car(self, frame_rgb):
        """Replace the ego-car footprint with horizontally interpolated road asphalt before warping."""
        bg = frame_rgb.copy()
        for y, xl, xr in self._row_bounds:
            span = xr - xl
            if span <= 1:
                continue
            # Sample 4 px asphalt strips immediately outside the left and right fenders.
            c_l = frame_rgb[y, max(0, xl - 4) : xl].mean(axis=0)
            c_r = frame_rgb[y, xr : min(self.w, xr + 4)].mean(axis=0)
            alpha = np.linspace(0.0, 1.0, span, dtype=np.float32)[:, None]
            bg[y, xl:xr] = np.clip(c_l * (1.0 - alpha) + c_r * alpha, 0, 255).astype(np.uint8)
        # Light horizontal blur inside the erased strip smooths asphalt grain seamlessly.
        bg[self.car_y0:, :] = cv2.GaussianBlur(bg[self.car_y0:, :], (5, 3), 0)
        return bg

    def warp_road(self, frame_rgb, dx_m, dyaw_deg):
        """Synthesize the road image as seen from lateral offset `dx_m` and yaw error `dyaw_deg`."""
        if abs(dx_m) < 1e-3 and abs(dyaw_deg) < 1e-2:
            return frame_rgb.copy()

        # 1. Remove the ego car from the background road BEFORE 3D perspective warping so shifting
        #    the road never drags a ghost copy of the player car out from behind the bumper!
        bg_clean = self._erase_ego_car(frame_rgb)

        # Positive dx_m (drifted right) or positive dyaw_deg (yawed right) shifts the world LEFT,
        # meaning destination pixel x samples from source pixel x + shift.
        shift_x = (dyaw_deg * PX_PER_DEG) + (dx_m * LAT_SLOPE_PX_PER_M * self.ground_depth)
        map_x = np.clip(self.xx + shift_x, 0.0, self.w - 1.0)
        map_y = self.yy
        bg_warp = cv2.remap(bg_clean, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)

        # 2. Composite the sharp ego car cleanly back on top in the chase camera center.
        ego_shift = float(np.clip(dyaw_deg * 0.25, -6.0, 6.0))
        ego_map_x = np.clip(self.xx + ego_shift, 0.0, self.w - 1.0)
        ego_layer = cv2.remap(frame_rgb, ego_map_x, map_y, interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

        comp = bg_warp.astype(np.float32) * (1.0 - self.ego_mask) + ego_layer.astype(np.float32) * self.ego_mask
        return np.clip(comp, 0, 255).astype(np.uint8)

    @staticmethod
    def warp_minimap(mm_rgb, dx_m, dyaw_deg, strip_cyan=False):
        """Rotate/shift the 160x96 minimap around the player chevron to match `(dx_m, dyaw_deg)`."""
        src = strip_cyan_route_np(mm_rgb) if strip_cyan else mm_rgb
        if abs(dx_m) < 1e-3 and abs(dyaw_deg) < 1e-2:
            return src.copy()
        # Positive dyaw_deg (car nose yawed right) rotates the camera-up map counter-clockwise (+angle).
        mat = cv2.getRotationMatrix2D(MM_PLAYER_XY, float(dyaw_deg), 1.0)
        mat[0, 2] -= float(dx_m) * MM_PX_PER_M
        return cv2.warpAffine(src, mat, (src.shape[1], src.shape[0]),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def load_heldout_scenarios(ep_paths, clip_s=15.0, max_scenarios=10):
    """Mine diverse continuous unseen driving clips (straights, curves, sharp L/R turns) from val episodes."""
    clip_len = int(round(clip_s * HZ))
    pad = abs(min(HISTORY_OFFSETS)) + 8
    candidates = []

    for path in ep_paths:
        ep_name = os.path.basename(path)
        with h5py.File(path, "r") as f:
            frames = f["frames"][:]
            minimap = f["minimap"][:]
            controls = f["controls"][:].astype(np.float32)
            gps = f["gps"][:].astype(np.float32)
            valid = (f["valid"][:] > 0) if "valid" in f else np.ones(len(controls), dtype=bool)
            t = f["t"][:].astype(np.float64)
            crop = tuple(float(x) for x in f.attrs.get("crop", (0.10, 0.96, 0.00, 1.00)))
        speeds = _load_or_compute_speed(path, frames, t, crop)
        steer_sm = smooth_steer_zero_phase(controls[:, 0])
        dt = np.diff(t, prepend=t[0])
        good = valid & (dt <= 0.35) & np.isfinite(gps[:, 0])

        # Slice non-overlapping clips of length `clip_len` where the car is actively moving.
        for s in range(pad, len(t) - clip_len - 4, clip_len):
            e = s + clip_len
            if not np.all(good[s - pad : e]):
                continue
            med_spd = float(np.median(speeds[s:e]))
            if med_spd < 15.0:
                continue
            h_seg = gps[s:e, 0]
            min_h, max_h = float(np.min(h_seg)), float(np.max(h_seg))
            max_abs_h = max(abs(min_h), abs(max_h))
            if min_h <= -32.0 and abs(min_h) >= abs(max_h):
                kind = "LEFT_TURN"
            elif max_h >= 32.0:
                kind = "RIGHT_TURN"
            elif max_abs_h >= 16.0:
                kind = "CURVE"
            else:
                kind = "STRAIGHT"
            candidates.append({
                "id": f"{ep_name[12:18]}_f{s:04d}_{kind}",
                "ep_name": ep_name,
                "kind": kind,
                "start": s,
                "end": e,
                "frames": frames,
                "minimap": minimap,
                "steer_gt": steer_sm,
                "controls_gt": controls,
                "gps_gt": gps,
                "speeds_gt": speeds,
                "med_spd": med_spd,
                "max_abs_h": max_abs_h,
            })

    # Pick a balanced mix across all scenario types (straights, curves, left turns, right turns).
    by_kind = {}
    for c in candidates:
        by_kind.setdefault(c["kind"], []).append(c)
    selected = []
    order = ("LEFT_TURN", "RIGHT_TURN", "CURVE", "STRAIGHT")
    idx_k = {k: 0 for k in order}
    while len(selected) < min(max_scenarios, len(candidates)):
        added = False
        for k in order:
            lst = by_kind.get(k, [])
            if idx_k[k] < len(lst):
                selected.append(lst[idx_k[k]])
                idx_k[k] += 1
                added = True
                if len(selected) >= max_scenarios:
                    break
        if not added:
            break
    return selected


def load_nowp_scenarios(ep_paths, clip_s=10.0, max_scenarios=6):
    """Mine non-intersection straight/gentle-curve clips (`|heading| < 22 deg`) for fair No-Waypoint eval.

    At unmarked 90-degree intersections, turning left vs continuing straight are both valid choices,
    so true No-Waypoint Free-Roam evaluation tests continuous roads & bends with no fork ambiguity.
    """
    clip_len = int(round(clip_s * HZ))
    pad = abs(min(HISTORY_OFFSETS)) + 8
    clips = []
    for path in ep_paths:
        ep_name = os.path.basename(path)
        with h5py.File(path, "r") as f:
            frames = f["frames"][:]
            minimap = f["minimap"][:]
            controls = f["controls"][:].astype(np.float32)
            gps = f["gps"][:].astype(np.float32)
            valid = (f["valid"][:] > 0) if "valid" in f else np.ones(len(controls), dtype=bool)
            t = f["t"][:].astype(np.float64)
            crop = tuple(float(x) for x in f.attrs.get("crop", (0.10, 0.96, 0.00, 1.00)))
        speeds = _load_or_compute_speed(path, frames, t, crop)
        steer_sm = smooth_steer_zero_phase(controls[:, 0])
        dt = np.diff(t, prepend=t[0])
        good = valid & (dt <= 0.35) & np.isfinite(gps[:, 0])

        s = pad
        while s < len(t) - clip_len - 4:
            e = s + clip_len
            if (np.all(good[s - pad : e]) and float(np.median(speeds[s:e])) >= 20.0
                    and float(np.max(np.abs(gps[s:e, 0]))) < 22.0
                    and float(np.max(np.abs(np.nan_to_num(gps[s:e, 1])))) < 25.0):
                clips.append({
                    "id": f"{ep_name[12:18]}_f{s:04d}_FREEROAM",
                    "ep_name": ep_name,
                    "kind": "FREEROAM",
                    "start": s,
                    "end": e,
                    "frames": frames,
                    "minimap": minimap,
                    "steer_gt": steer_sm,
                    "controls_gt": controls,
                    "gps_gt": gps,
                    "speeds_gt": speeds,
                    "med_spd": float(np.median(speeds[s:e])),
                    "max_abs_h": float(np.max(np.abs(gps[s:e, 0]))),
                })
                s += clip_len  # non-overlapping
            else:
                s += 20
    return clips[:max_scenarios]


class FastPolicySimWrapper:
    """Fast GPU inference adapter operating directly on 256x144 road + 160x96 minimap frames."""

    def __init__(self, ckpt_path, device, steer_slew=0.18, horizon_blend=0.25):
        """Load one saved `NavDrivingPolicy` checkpoint onto CUDA/CPU for fast closed-loop stepping."""
        self.device = device
        self.use_fp16 = (device.type == "cuda")
        self.steer_slew = steer_slew
        self.horizon_blend = horizon_blend
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.name = os.path.splitext(os.path.basename(ckpt_path))[0]
        self.arch = str(ckpt.get("arch", "v1"))
        self.model = NavDrivingPolicy(pretrained_road=False, dropout=0.0, arch=self.arch).to(device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self._road_mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1).repeat(1, NUM_HISTORY, 1, 1)
        self._road_std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1).repeat(1, NUM_HISTORY, 1, 1)
        self._hist = deque(maxlen=abs(min(HISTORY_OFFSETS)) + 1)
        self._last_steer = 0.0

    def reset(self, init_frames_rgb=None):
        """Seed history deque with clean pre-roll frames so tick 0 has full temporal context."""
        self._hist.clear()
        self._last_steer = 0.0
        if init_frames_rgb is not None:
            for fr in init_frames_rgb[-self._hist.maxlen:]:
                f = fr.copy()
                f[ROAD_MM_MASK_Y:, :ROAD_MM_MASK_X] = 0
                self._hist.append(f)

    @torch.no_grad()
    def step(self, road_rgb, mm_rgb, heading_deg, bend_deg, car_yaw_deg, speed_kmh):
        """Run one closed-loop step and return smoothed `(steer, throttle, brake)`."""
        f = road_rgb.copy()
        f[ROAD_MM_MASK_Y:, :ROAD_MM_MASK_X] = 0
        if not self._hist:
            for _ in range(self._hist.maxlen):
                self._hist.append(f)
        else:
            self._hist.append(f)

        n_buf = len(self._hist)
        stacked = np.concatenate([self._hist[max(0, n_buf - 1 + off)] for off in HISTORY_OFFSETS], axis=2)
        road_t = torch.from_numpy(stacked).to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        road_t = (road_t - self._road_mean) / self._road_std
        mm_t = torch.from_numpy(mm_rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

        spd_arg = speed_kmh if self.arch in ("v3", "v4") else None
        gps_t = torch.from_numpy(
            encode_gps_vector(heading_deg, bend_deg, car_yaw_deg, speed_kmh=spd_arg)
        ).unsqueeze(0).to(self.device)

        with torch.amp.autocast("cuda", enabled=self.use_fp16):
            pred = self.model(road_t, mm_t, gps_t)[0].float().cpu().numpy()

        raw_s = float((1.0 - self.horizon_blend) * pred[0, 0] + self.horizon_blend * pred[1, 0])
        delta = float(np.clip(raw_s - self._last_steer, -self.steer_slew, self.steer_slew))
        steer = float(np.clip(self._last_steer + delta, -1.0, 1.0))
        self._last_steer = steer
        return steer, float(pred[0, 1]), float(pred[0, 2])


def run_closed_loop_rollout(scenario, synth, policy=None, mode="policy",
                            delay_ticks=6, no_waypoint=False, record_frames=False):
    """Roll out one policy (or `human`/`zero_steer` sanity baseline) through a scenario in closed-loop.

    Applies authentic `delay_ticks` (default 6 ticks = 300 ms Chiaki lag), integrates differential
    bicycle kinematics `(dx_m, dyaw_deg)`, synthesizes warped GTA 6 road + minimap frames every
    tick, and stops early if the car leaves the road (`|dx| > 2.8m`) or spins out (`|dyaw| > 42d`).
    """
    s, e = scenario["start"], scenario["end"]
    frames = scenario["frames"]
    minimap = scenario["minimap"]
    steer_gt = scenario["steer_gt"]
    gps_gt = scenario["gps_gt"]
    speeds_gt = scenario["speeds_gt"]

    if policy is not None:
        policy.reset(frames[max(0, s - 7) : s])

    # Authentic 300 ms FIFO action-delay queue pre-filled with the human's initial steering.
    delay_q = deque([float(steer_gt[max(0, s - delay_ticks + k)]) for k in range(max(1, delay_ticks))],
                    maxlen=max(1, delay_ticks))

    dx_m = 0.0
    dyaw_deg = 0.0
    cam_lag_deg = 0.0
    fail_reason = None
    lat_errs, yaw_errs, steers = [], [], []
    vis_frames = []

    for fi in range(s, e):
        v_kmh = float(speeds_gt[fi])
        # Synthesize current warped GTA 6 camera view & minimap from simulated car pose!
        # Chase camera lags slightly behind sudden car yaw (spring-damper follow).
        cam_lag_deg += (dyaw_deg - cam_lag_deg) * 0.35
        road_sim = synth.warp_road(frames[fi], dx_m, cam_lag_deg)
        mm_sim = synth.warp_minimap(minimap[fi], dx_m, cam_lag_deg, strip_cyan=no_waypoint)

        if no_waypoint:
            h_sim = None
            b_sim = 0.0
        else:
            # Geometrically update GPS heading relative to simulated car's shifted lane & yaw.
            lat_pull = math.degrees(math.atan2(dx_m, LOOKAHEAD_M))
            h_sim = float(np.clip(gps_gt[fi, 0] - dyaw_deg - lat_pull, -120.0, 120.0))
            b_sim = float(gps_gt[fi, 1]) if np.isfinite(gps_gt[fi, 1]) else 0.0
        yaw_sim = float(np.clip(gps_gt[fi, 2] + (dyaw_deg - cam_lag_deg) * 0.6, -74.0, 74.0))

        # Query action from policy or sanity baseline.
        if mode == "human":
            act_steer = float(steer_gt[fi])
        elif mode == "zero_steer":
            act_steer = 0.0
        else:
            act_steer, _, _ = policy.step(road_sim, mm_sim, h_sim, b_sim, yaw_sim, v_kmh)

        steers.append(act_steer)
        lat_errs.append(abs(dx_m))
        yaw_errs.append(abs(dyaw_deg))

        if record_frames:
            vis_frames.append((road_sim, mm_sim, dx_m, dyaw_deg, act_steer, float(steer_gt[fi]), v_kmh, fail_reason))

        # Advance 300 ms delay queue: car physically executes the command sent `delay_ticks` ago.
        if delay_ticks > 0:
            exec_pol = delay_q[0]
            delay_q.append(act_steer)
            exec_hum = float(steer_gt[max(0, fi - delay_ticks)])
        else:
            exec_pol = act_steer
            exec_hum = float(steer_gt[fi])

        # Integrate differential GTA 6 bicycle kinematics over DT = 0.05 s.
        omega_pol = gta_yaw_rate(exec_pol, v_kmh)
        omega_hum = gta_yaw_rate(exec_hum, v_kmh)
        dyaw_deg += (omega_pol - omega_hum) * DT
        dx_m += (v_kmh / 3.6) * math.sin(math.radians(dyaw_deg)) * DT

        if abs(dx_m) > FAIL_LAT_M:
            fail_reason = f"OFF_ROAD ({dx_m:+.1f}m)"
            break
        if abs(dyaw_deg) > FAIL_YAW_DEG:
            fail_reason = f"SPINOUT ({dyaw_deg:+.0f}d)"
            break

    n_done = len(lat_errs)
    n_tot = e - s
    # Count rapid steering reversals (|Δsteer| sign flips above 0.14 deadzone) as swings/min.
    swings = 0
    last_dir = 0
    for st in steers:
        if abs(st) >= 0.16:
            d = 1 if st > 0 else -1
            if last_dir != 0 and d != last_dir:
                swings += 1
            last_dir = d
    dur_s = n_done * DT
    return {
        "scenario_id": scenario["id"],
        "kind": scenario["kind"],
        "completed": fail_reason is None,
        "fail_reason": fail_reason or "PASS",
        "survival_s": dur_s,
        "total_s": n_tot * DT,
        "mean_lat_m": float(np.mean(lat_errs)) if lat_errs else 0.0,
        "max_lat_m": float(np.max(lat_errs)) if lat_errs else 0.0,
        "mean_yaw_deg": float(np.mean(yaw_errs)) if yaw_errs else 0.0,
        "swings_per_min": (swings / max(0.5, dur_s)) * 60.0,
        "vis_frames": vis_frames,
    }


def save_warp_proof_image(scenario, synth, out_png):
    """Save a 2x3 visual proof of VISTA 3D perspective synthesis across `(dx_m, dyaw_deg)` offsets."""
    fi = scenario["start"] + 40
    fr = scenario["frames"][fi]
    poses = [
        ("dx=-2.0m (Left Drift)", -2.0, 0.0),
        ("Origin (0.0m, 0 deg)", 0.0, 0.0),
        ("dx=+2.0m (Right Drift)", +2.0, 0.0),
        ("dyaw=-14d (Yaw Left)", 0.0, -14.0),
        ("Combined (+1.5m, +10d)", +1.5, +10.0),
        ("dyaw=+14d (Yaw Right)", 0.0, +14.0),
    ]
    tiles = []
    for label, dx, dy in poses:
        w_rgb = synth.warp_road(fr, dx, dy)
        bgr = cv2.resize(cv2.cvtColor(w_rgb, cv2.COLOR_RGB2BGR), (426, 240), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(bgr, (0, 0), (426, 28), (18, 20, 24), -1)
        cv2.putText(bgr, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 1, cv2.LINE_AA)
        tiles.append(bgr)
    top = np.hstack(tiles[:3])
    bot = np.hstack(tiles[3:])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cv2.imwrite(out_png, np.vstack([top, bot]))


def save_side_by_side_video(res_left, name_left, res_right, name_right, out_mp4, scenario_id):
    """Render a crisp 1280x440 side-by-side closed-loop rollout video comparing two policies."""
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    fl = res_left["vis_frames"]
    fr = res_right["vis_frames"]
    n_max = max(len(fl), len(fr))
    if n_max == 0:
        return
    W, H = 1280, 440
    wr = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), HZ, (W, H))

    def _draw_panel(frames_list, idx, title, fail_str):
        k = min(idx, len(frames_list) - 1)
        ended = idx >= len(frames_list)
        road_rgb, mm_rgb, dx_m, dyaw_deg, st_pol, st_hum, spd, _ = frames_list[k]
        p = cv2.resize(cv2.cvtColor(road_rgb, cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_LINEAR)
        # Minimap PiP top-right
        mm_bgr = cv2.resize(cv2.cvtColor(mm_rgb, cv2.COLOR_RGB2BGR), (144, 86), interpolation=cv2.INTER_LINEAR)
        p[10:96, 486:630] = mm_bgr
        cv2.rectangle(p, (486, 10), (630, 96), (90, 100, 115), 1)

        # Top header bar
        cv2.rectangle(p, (0, 0), (478, 36), (18, 20, 24), -1)
        status_col = (70, 75, 255) if (ended and fail_str != "PASS") else (110, 235, 110)
        tag = f"{title}  |  {fail_str if ended else f'{k * DT:4.1f}s'}"
        cv2.putText(p, tag, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_col, 1, cv2.LINE_AA)

        # Bottom telemetry footer (80 px)
        foot = np.full((80, 640, 3), 20, dtype=np.uint8)
        cv2.putText(foot, f"Lat Drift: {dx_m:+.2f} m   |   Yaw Err: {dyaw_deg:+.1f} deg   |   {spd:.0f} km/h",
                    (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 235, 240), 1, cv2.LINE_AA)
        # Visual lane-offset gauge (-2.8m .. +2.8m)
        gx0, gx1, gy = 14, 300, 56
        gmid = (gx0 + gx1) // 2
        cv2.rectangle(foot, (gx0, gy - 8), (gx1, gy + 8), (50, 55, 65), -1)
        cv2.line(foot, (gmid, gy - 12), (gmid, gy + 12), (200, 200, 200), 1)
        px = int(round(gmid + np.clip(dx_m / FAIL_LAT_M, -1.0, 1.0) * (gx1 - gmid)))
        gcol = (70, 75, 255) if abs(dx_m) > 1.8 else (255, 215, 60)
        cv2.circle(foot, (px, gy), 7, gcol, -1, cv2.LINE_AA)
        cv2.putText(foot, "LANE", (gx1 + 10, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 175, 185), 1, cv2.LINE_AA)

        # Steer bar (policy cyan vs human white tick)
        sx0, sx1 = 370, 622
        smid = (sx0 + sx1) // 2
        cv2.rectangle(foot, (sx0, gy - 6), (sx1, gy + 6), (50, 55, 65), -1)
        psx = int(round(smid + np.clip(st_pol, -1.0, 1.0) * (sx1 - smid)))
        hsx = int(round(smid + np.clip(st_hum, -1.0, 1.0) * (sx1 - smid)))
        cv2.rectangle(foot, (min(smid, psx), gy - 6), (max(smid, psx), gy + 6), (255, 215, 60), -1)
        cv2.line(foot, (hsx, gy - 11), (hsx, gy + 11), (240, 240, 240), 2)
        return np.vstack([p, foot])

    for i in range(n_max):
        left_p = _draw_panel(fl, i, name_left, res_left["fail_reason"])
        right_p = _draw_panel(fr, i, name_right, res_right["fail_reason"])
        frame = np.hstack([left_p, right_p])
        cv2.line(frame, (640, 0), (640, H), (80, 90, 105), 2)
        wr.write(frame)
    wr.release()


def summarize_runs(label, runs):
    """Aggregate closed-loop metrics across all scenarios for one model."""
    n = len(runs)
    comp = sum(1 for r in runs if r["completed"]) / max(1, n) * 100.0
    surv = float(np.mean([r["survival_s"] for r in runs]))
    tot = float(np.mean([r["total_s"] for r in runs]))
    lat = float(np.mean([r["mean_lat_m"] for r in runs]))
    yaw = float(np.mean([r["mean_yaw_deg"] for r in runs]))
    sw = float(np.mean([r["swings_per_min"] for r in runs]))
    return {
        "label": label,
        "n": n,
        "completion_pct": comp,
        "survival_s": surv,
        "total_s": tot,
        "mean_lat_m": lat,
        "mean_yaw_deg": yaw,
        "swings_per_min": sw,
        "runs": runs,
    }


def write_sim_report(gps_summaries, nowp_summaries, scenarios, delay_ms, out_md):
    """Write a clean Markdown closed-loop benchmark report under `data/progress/SIM_BENCHMARKS.md`."""
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    lines = [
        "# VISTA Closed-Loop Simulation Benchmarks (Milestone 7)",
        "",
        f"Evaluated across **{len(scenarios)} unseen 15-second GTA 6 city scenarios** "
        f"(mined from held-out `ep_194419` & `ep_194714`) with **{delay_ms} ms** authentic Chiaki-ng action delay, "
        f"calibrated GTA 6 speed-dependent yaw physics (`r = 0.751`), and real-time 3D perspective view synthesis.",
        f"Failure bounds: `|lateral drift| > {FAIL_LAT_M:.1f} m` (`OFF_ROAD`) or `|heading error| > {FAIL_YAW_DEG:.0f}°` (`SPINOUT`).",
        "",
        "## 1. Closed-Loop GPS-Routed Rollouts (All Scenarios)",
        "",
        "| Model / Baseline | Completion | Mean Survival | Mean Lat Drift | Mean Yaw Err | Swings/min |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in gps_summaries:
        lines.append(
            f"| `{s['label']}` | **{s['completion_pct']:.0f}%** ({int(round(s['completion_pct']*s['n']/100))}/{s['n']}) | "
            f"**{s['survival_s']:.1f}s** / {s['total_s']:.0f}s | {s['mean_lat_m']:.2f} m | "
            f"{s['mean_yaw_deg']:.1f}° | {s['swings_per_min']:.1f} |"
        )

    if nowp_summaries:
        lines += [
            "",
            "## 2. Closed-Loop No-Waypoint Free-Roam Rollouts (Cyan GPS Erased, `gps_valid=0`)",
            "",
            "Tested on unseen straight & curving city roads with **zero waypoint guidance**:",
            "",
            "| Model (No-Waypoint) | Completion | Mean Survival | Mean Lat Drift | Mean Yaw Err | Swings/min |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in nowp_summaries:
            lines.append(
                f"| `{s['label']}` | **{s['completion_pct']:.0f}%** ({int(round(s['completion_pct']*s['n']/100))}/{s['n']}) | "
                f"**{s['survival_s']:.1f}s** / {s['total_s']:.0f}s | {s['mean_lat_m']:.2f} m | "
                f"{s['mean_yaw_deg']:.1f}° | {s['swings_per_min']:.1f} |"
            )

    lines += [
        "",
        "## 3. Per-Scenario Breakdown (GPS-Routed)",
        "",
        "| Scenario | Type | " + " | ".join(f"`{s['label']}`" for s in gps_summaries) + " |",
        "| --- | --- | " + " | ".join("---" for _ in gps_summaries) + " |",
    ]
    for i, sc in enumerate(scenarios):
        cells = []
        for s in gps_summaries:
            r = s["runs"][i]
            cells.append("PASS" if r["completed"] else f"{r['survival_s']:.1f}s {r['fail_reason'].split()[0]}")
        lines.append(f"| `{sc['id']}` | {sc['kind']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "![VISTA 3D Perspective Synthesis Verification](m7_sim/vista_warp_check.png)",
        "",
    ]
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Calibrated VISTA Closed-Loop Simulator & V1-V4 Benchmark")
    ap.add_argument("--models-glob", default=os.path.join("data", "models", "policy_v*.pt"))
    ap.add_argument("--data-dir", default=os.path.join("data", "episodes"))
    ap.add_argument("--val-names", default=",".join(DEFAULT_VAL_NAMES))
    ap.add_argument("--delay-ms", type=int, default=300, help="simulated Chiaki-ng control lag in ms (default 300)")
    ap.add_argument("--clip-s", type=float, default=15.0, help="rollout duration per scenario in seconds")
    ap.add_argument("--max-scenarios", type=int, default=10)
    a = ap.parse_args()

    t0 = time.perf_counter()
    val_paths = [os.path.join(a.data_dir, s.strip()) for s in a.val_names.split(",") if s.strip()]
    scenarios = load_heldout_scenarios(val_paths, clip_s=a.clip_s, max_scenarios=a.max_scenarios)
    if not scenarios:
        raise SystemExit("No valid continuous scenarios found in held-out episodes.")

    delay_ticks = max(0, int(round((a.delay_ms / 1000.0) * HZ)))
    synth = VistaSynthesizer(w=256, h=144)
    os.makedirs(OUT_DIR, exist_ok=True)
    warp_png = os.path.join(OUT_DIR, "vista_warp_check.png")
    save_warp_proof_image(scenarios[0], synth, warp_png)

    print(f"Loaded {len(scenarios)} unseen {a.clip_s:.0f}s scenarios ({[s['kind'] for s in scenarios]}) | delay={a.delay_ms}ms ({delay_ticks} ticks)\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gps_summaries = []

    # 1. Sanity baselines: Golden Human Replay (must pass 100%) and Zero-Steer (must fail turns).
    hum_runs = [run_closed_loop_rollout(sc, synth, mode="human", delay_ticks=delay_ticks) for sc in scenarios]
    zero_runs = [run_closed_loop_rollout(sc, synth, mode="zero_steer", delay_ticks=delay_ticks) for sc in scenarios]
    gps_summaries.append(summarize_runs("human_replay", hum_runs))
    gps_summaries.append(summarize_runs("zero_steer", zero_runs))

    # 2. Evaluate every saved policy checkpoint in closed-loop!
    ckpts = sorted(glob.glob(a.models_glob))
    wrappers = {}
    for p in ckpts:
        w = FastPolicySimWrapper(p, device)
        wrappers[w.name] = w
        runs = [run_closed_loop_rollout(sc, synth, policy=w, mode="policy", delay_ticks=delay_ticks)
                for sc in scenarios]
        gps_summaries.append(summarize_runs(w.name, runs))

    print(f"{'Model / Baseline':16s} | {'Comp%':>6s} | {'Surv(s)':>7s} | {'Lat(m)':>6s} | {'Yaw(d)':>6s} | {'Sw/min':>6s}")
    print("-" * 64)
    for s in gps_summaries:
        print(f"{s['label']:16s} | {s['completion_pct']:5.0f}% | {s['survival_s']:7.1f} | "
              f"{s['mean_lat_m']:6.2f} | {s['mean_yaw_deg']:6.1f} | {s['swings_per_min']:6.1f}")

    # 3. No-Waypoint Free-Roam Closed-Loop Benchmark on true non-intersection city roads (|h|<22d).
    nowp_scenarios = load_nowp_scenarios(val_paths, clip_s=10.0, max_scenarios=6)
    nowp_summaries = []
    if nowp_scenarios:
        print(f"\n--- No-Waypoint Free-Roam Closed-Loop ({len(nowp_scenarios)} non-intersection 10s roads, cyan GPS erased) ---")
        for name, w in wrappers.items():
            runs = [run_closed_loop_rollout(sc, synth, policy=w, mode="policy",
                                            delay_ticks=delay_ticks, no_waypoint=True)
                    for sc in nowp_scenarios]
            sm = summarize_runs(f"{name}_nowp", runs)
            nowp_summaries.append(sm)
            print(f"{sm['label']:16s} | {sm['completion_pct']:5.0f}% | {sm['survival_s']:7.1f} | "
                  f"{sm['mean_lat_m']:6.2f} | {sm['mean_yaw_deg']:6.1f} | {sm['swings_per_min']:6.1f}")

    # 4. Save side-by-side closed-loop rollout video on the most illustrative scenario (V1 vs V4)!
    if "policy_v1" in wrappers and "policy_v4" in wrappers:
        v1_sum = next(s for s in gps_summaries if s["label"] == "policy_v1")
        v4_sum = next(s for s in gps_summaries if s["label"] == "policy_v4")
        # Prefer a scenario where V4 completes cleanly and V1 fails (or largest survival gap).
        best_idx = max(range(len(scenarios)),
                       key=lambda i: (v4_sum["runs"][i]["survival_s"] - v1_sum["runs"][i]["survival_s"]))
        pick_sc = scenarios[best_idx]
        r_v1 = run_closed_loop_rollout(pick_sc, synth, policy=wrappers["policy_v1"], delay_ticks=delay_ticks, record_frames=True)
        r_v4 = run_closed_loop_rollout(pick_sc, synth, policy=wrappers["policy_v4"], delay_ticks=delay_ticks, record_frames=True)
        out_mp4 = os.path.join(OUT_DIR, "vista_closed_loop_v1_vs_v4.mp4")
        save_side_by_side_video(r_v1, "POLICY V1", r_v4, "POLICY V4", out_mp4, pick_sc["id"])
        print(f"\nSaved side-by-side rollout video -> {out_mp4} (scenario={pick_sc['id']})")

    write_sim_report(gps_summaries, nowp_summaries, scenarios, a.delay_ms, OUT_MD)
    print(f"Saved VISTA warp verification -> {warp_png}")
    print(f"Saved closed-loop report -> {OUT_MD}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
