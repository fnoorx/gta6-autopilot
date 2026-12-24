"""
ingest_video.py - Milestone 7 (Step 2a): Automated No-Waypoint Video Ingestor + Hindsight Intent.

Turns ANY raw 16:9 GTA 6 driving MP4 (YouTube free-roam, PS5 Share capture, or unrouted clips —
ZERO waypoints needed!) into clean v2 HDF5 training episodes under `data/episodes_idm/`:

  1. Resamples any input FPS (24/30/60 fps) cleanly to exact 20.0 Hz.
  2. Auto-filters non-driving segments: rejects pause menus, cutscenes, loading screens, and
     on-foot/intro cards via `RouteTracker.in_gameplay`, splits across YouTube jump-cuts, and
     trims prolonged parked/idle stretches (>10 s at <1.5 km/h).
  3. Runs `IDMPredictor` (`data/models/idm_v1.pt`, ~340 fps FP16) + Radial VO + horizon pan to
     recover `[steer, throttle, brake]` completely waypoint-free.
  4. Extracts **Hindsight Turn Intent** `(hindsight_heading, hindsight_bend, car_yaw)` directly
     from the driver's realized future trajectory (`t+0.2s .. t+2.7s`) whenever no cyan GPS route
     is present:
       - Turns (`|h| >= 16 deg` or `|b| >= 20 deg`): populated with calibrated turn intent so the
         policy learns crisp turn mechanics from unrouted footage without ever needing a waypoint.
       - Straight / gentle roads: marked `NaN` (`gps_valid = 0`) so the policy simultaneously learns
         true No-Waypoint Free-Roam road following.
  5. Writes exact `record.py` v2 HDF5 episodes into `data/episodes_idm/` (strictly separated from
     gold-standard human DualSense episodes in `data/episodes/`).

Usage:
    python ingest_video.py path/to/gta6_freeroam.mp4 --lead-ticks 3
    python ingest_video.py path/to/videos_folder/ --out-dir data/episodes_idm
"""
import argparse
import glob
import os
import time

import cv2
import h5py
import numpy as np

from drive_test import RouteTracker, minimap_crop
from idm import IDMPredictor, compute_horizon_pan, strip_cyan_route_np
from record import CROP, HZ, MM_H, MM_W, OUT_H, OUT_W, SCHEMA_VERSION, preprocess_minimap, preprocess_road
from train_policy import estimate_episode_speeds

# Empirically calibrated Hindsight Intent weights (fitted against real GTA 6 GPS on ep_194419:
# r_heading = 0.761, r_bend = 0.697).
HINDSIGHT_PAN_H = 0.389
HINDSIGHT_STEER_H = 0.047
HINDSIGHT_PAN_B = 0.116
HINDSIGHT_STEER_B = 0.593

# Minimum future turn angle (deg) before assigning Hindsight Intent vs pure No-Waypoint free-roam.
HINDSIGHT_TURN_H_DEG = 16.0
HINDSIGHT_TURN_B_DEG = 20.0
SCENE_CUT_DIFF = 42.0       # mean RGB absdiff threshold detecting a YouTube edit / jump-cut
MAX_IDLE_S = 10.0           # trim parked / on-foot idling longer than 10 seconds
MIN_CHUNK_FRAMES = 120      # ignore tiny <6 s driving snippets
MAX_CHUNK_FRAMES = 6000     # auto-split long videos into clean 5-min episodes


def compute_hindsight_gps(pan, idm_ctrl, tracker_gps, has_real_gps, strip_real_gps=False):
    """Build `[heading, bend, car_yaw]` per frame using live GPS if present, else Hindsight Intent.

    For unrouted driving frames (`not has_real_gps` or `strip_real_gps=True`), integrates future
    horizon yaw pan and IDM steering over near (`+0.2s..+1.4s`) and far (`+1.2s..+2.7s`) windows
    to recover the driver's realized turn intention without any GPS waypoint. Straight/gentle road
    segments keep `NaN` heading/bend so the neural policy learns true no-waypoint free-roam driving.
    """
    n = len(pan)
    cs_p = np.concatenate([[0.0], np.cumsum(pan.astype(np.float64))])
    cs_s = np.concatenate([[0.0], np.cumsum(idm_ctrl[:, 0].astype(np.float64))])

    p_near = np.array([cs_p[min(n, i + 28)] - cs_p[min(n, i + 4)] for i in range(n)], dtype=np.float32)
    s_near = np.array([cs_s[min(n, i + 20)] - cs_s[min(n, i)] for i in range(n)], dtype=np.float32)
    p_far = np.array([cs_p[min(n, i + 54)] - cs_p[min(n, i + 24)] for i in range(n)], dtype=np.float32)
    s_far = np.array([cs_s[min(n, i + 46)] - cs_s[min(n, i + 16)] for i in range(n)], dtype=np.float32)

    h_hat = np.clip(p_near * HINDSIGHT_PAN_H + s_near * HINDSIGHT_STEER_H, -100.0, 100.0)
    b_hat = np.clip(p_far * HINDSIGHT_PAN_B + s_far * HINDSIGHT_STEER_B, -100.0, 100.0)

    out = np.full((n, 3), np.nan, dtype=np.float32)
    out[:, 2] = tracker_gps[:, 2]  # calibrated chevron car_yaw works with or without waypoints!

    n_real, n_hindsight, n_freeroam = 0, 0, 0
    for i in range(n):
        if (not strip_real_gps) and has_real_gps[i]:
            out[i] = tracker_gps[i]
            n_real += 1
        elif i < n - 32 and (abs(float(h_hat[i])) >= HINDSIGHT_TURN_H_DEG or abs(float(b_hat[i])) >= HINDSIGHT_TURN_B_DEG):
            out[i, 0] = float(h_hat[i])
            out[i, 1] = float(b_hat[i])
            n_hindsight += 1
        else:
            # Straight / gentle road with no waypoint: leave heading & bend as NaN (free-roam!).
            out[i, 0] = np.nan
            out[i, 1] = np.nan
            n_freeroam += 1

    return out, {"real_gps": n_real, "hindsight_turns": n_hindsight, "freeroam_straight": n_freeroam}


def _extract_20hz_frames(video_path, max_seconds=None, force_no_waypoint=False):
    """Stream-decode a video at exact 20.0 Hz into road/minimap arrays + gameplay/cut masks."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps < 5.0 or src_fps > 240.0:
        src_fps = 30.0
    step_s = 1.0 / HZ
    next_t = 0.0
    frame_idx = 0

    tracker = RouteTracker()
    roads, mms, ts = [], [], []
    in_game_mask, cut_mask = [], []
    tracker_gps, has_real_gps = [], []
    prev_road = None

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            cur_t = frame_idx / src_fps
            frame_idx += 1
            if max_seconds is not None and cur_t > max_seconds:
                break
            if cur_t + 1e-6 < next_t:
                continue
            while next_t <= cur_t + 1e-6:
                next_t += step_s

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            road = preprocess_road(rgb)
            mm_raw = minimap_crop(rgb)
            mm_small = preprocess_minimap(mm_raw)
            if force_no_waypoint:
                mm_small = strip_cyan_route_np(mm_small)
                mm_track = strip_cyan_route_np(mm_raw)
            else:
                mm_track = mm_raw

            info = tracker.update(mm_track)
            is_cut = False
            if prev_road is not None:
                diff = float(np.mean(cv2.absdiff(road, prev_road)))
                if diff >= SCENE_CUT_DIFF:
                    is_cut = True
                    tracker.reset()
            prev_road = road

            roads.append(road)
            mms.append(mm_small)
            ts.append(cur_t)
            in_game_mask.append(bool(tracker.in_gameplay))
            cut_mask.append(is_cut)
            has_g = (info is not None and info.heading is not None and np.isfinite(info.heading))
            has_real_gps.append(bool(has_g))
            tracker_gps.append([
                float(info.heading) if has_g else np.nan,
                float(info.bend) if has_g else np.nan,
                float(info.car_yaw) if info is not None else 0.0,
            ])
    finally:
        cap.release()

    if not roads:
        return None
    return {
        "frames": np.stack(roads, axis=0),
        "minimap": np.stack(mms, axis=0),
        "t": np.asarray(ts, dtype=np.float64),
        "in_game": np.asarray(in_game_mask, dtype=bool),
        "is_cut": np.asarray(cut_mask, dtype=bool),
        "tracker_gps": np.asarray(tracker_gps, dtype=np.float32),
        "has_real_gps": np.asarray(has_real_gps, dtype=bool),
        "src_fps": src_fps,
    }


def _build_valid_mask(in_game, is_cut, idm_valid, speeds, pan):
    """Combine gameplay presence, jump-cuts, wild camera swings, and prolonged parked trimming."""
    n = len(in_game)
    valid = in_game & idm_valid & (~is_cut)

    # Reject extreme manual right-stick camera whips (|pan| > 18 px/tick).
    whip = np.abs(pan) > 18.0
    if np.any(whip):
        # Pad 4 ticks around camera whips so training windows don't straddle a look-behind spin.
        k = np.ones(9, dtype=np.int32)
        whip_pad = np.convolve(whip.astype(np.int32), k, mode="same") > 0
        valid &= ~whip_pad

    # Trim prolonged stationary / on-foot stretches (> MAX_IDLE_S at < 1.5 km/h), keeping brief traffic stops.
    max_idle_ticks = int(MAX_IDLE_S * HZ)
    idle_run = 0
    for i in range(n):
        if valid[i] and speeds[i] < 1.5:
            idle_run += 1
            if idle_run > max_idle_ticks:
                valid[i] = False
        else:
            idle_run = 0
    return valid


def _write_v2_episode(out_path, frames, minimap, controls, gps, valid, t, src_name, tag="idm_freeroam"):
    """Write a standard v2 HDF5 episode compatible 1:1 with `train_policy.py` and `record.py`."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("frames", data=frames, dtype="u1", chunks=(min(100, len(t)), OUT_H, OUT_W, 3), compression="lzf")
        f.create_dataset("minimap", data=minimap, dtype="u1", chunks=(min(100, len(t)), MM_H, MM_W, 3), compression="lzf")
        f.create_dataset("controls", data=controls.astype(np.float32), dtype="f4")
        f.create_dataset("gps", data=gps.astype(np.float32), dtype="f4")
        f.create_dataset("valid", data=valid.astype(np.uint8), dtype="u1")
        f.create_dataset("t", data=t.astype(np.float64), dtype="f8")
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["hz"] = HZ
        f.attrs["crop"] = CROP
        f.attrs["frame_size"] = (OUT_W, OUT_H)
        f.attrs["minimap_size"] = (MM_W, MM_H)
        f.attrs["tag"] = tag
        f.attrs["source"] = f"idm_ingest:{src_name}"


def ingest_video(video_path, predictor, out_dir, lead_ticks=3, max_seconds=None,
                 force_no_waypoint=False, tag="idm_freeroam"):
    """Run the full no-waypoint ingestion pipeline on one MP4 and return written HDF5 paths."""
    t0 = time.perf_counter()
    stem = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\n[INGEST] {video_path} (lead_ticks={lead_ticks}, force_no_wp={force_no_waypoint})...")

    raw = _extract_20hz_frames(video_path, max_seconds=max_seconds, force_no_waypoint=force_no_waypoint)
    if raw is None or len(raw["t"]) < MIN_CHUNK_FRAMES:
        print(f"  Skipped: too few frames.")
        return []

    n = len(raw["t"])
    # Synthesize monotonic 20 Hz timestamps with +2.0s jumps across detected video edits so
    # `train_policy.py` (`dt <= 0.35`) automatically blocks windows from crossing YouTube jump-cuts!
    t_clean = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        t_clean[i] = t_clean[i - 1] + (2.0 if raw["is_cut"][i] else (1.0 / HZ))

    speeds = estimate_episode_speeds(raw["frames"], t_clean, crop=CROP)
    pan = compute_horizon_pan(raw["frames"], t_clean)
    controls, idm_valid = predictor.predict_episode(
        raw["frames"], raw["minimap"], speeds, pan, batch_size=64, lead_ticks=lead_ticks
    )
    gps, gps_stats = compute_hindsight_gps(
        pan, controls, raw["tracker_gps"], raw["has_real_gps"], strip_real_gps=force_no_waypoint
    )
    valid = _build_valid_mask(raw["in_game"], raw["is_cut"], idm_valid, speeds, pan)

    keep_pct = float(valid.mean() * 100.0)
    print(f"  Decoded {n:,} frames ({n / HZ:.1f}s @ 20 Hz from {raw['src_fps']:.1f} fps) in {time.perf_counter() - t0:.1f}s")
    print(f"  Valid driving: {int(valid.sum()):,}/{n:,} ({keep_pct:.1f}%) | "
          f"real_gps={gps_stats['real_gps']} hindsight_turns={gps_stats['hindsight_turns']} "
          f"freeroam_straight={gps_stats['freeroam_straight']} | med_spd={float(np.median(speeds[valid])) if valid.any() else 0:.1f} km/h")

    if int(valid.sum()) < MIN_CHUNK_FRAMES:
        print("  Skipped: insufficient clean driving footage after quality filtering.")
        return []

    # Split into <=5 min HDF5 episodes so training stays clean and modular.
    written = []
    part = 0
    for s in range(0, n, MAX_CHUNK_FRAMES):
        e = min(n, s + MAX_CHUNK_FRAMES)
        if int(valid[s:e].sum()) < MIN_CHUNK_FRAMES:
            continue
        part += 1
        out_path = os.path.join(out_dir, f"idm_{stem}_p{part:02d}.h5")
        _write_v2_episode(
            out_path,
            raw["frames"][s:e],
            raw["minimap"][s:e],
            controls[s:e],
            gps[s:e],
            valid[s:e],
            t_clean[s:e] - t_clean[s],
            src_name=os.path.basename(video_path),
            tag=tag,
        )
        written.append(out_path)
        print(f"  -> Wrote {out_path} ({e - s:,} fr, {int(valid[s:e].sum()):,} valid)")
    return written


def main():
    ap = argparse.ArgumentParser(description="Auto-label raw GTA 6 driving MP4s via Waypoint-Free IDM + Hindsight Intent")
    ap.add_argument("inputs", nargs="+", help="MP4 file(s), glob pattern(s), or directory of videos")
    ap.add_argument("--idm", default=os.path.join("data", "models", "idm_v1.pt"))
    ap.add_argument("--out-dir", default=os.path.join("data", "episodes_idm"))
    ap.add_argument("--lead-ticks", type=int, default=3,
                    help="20 Hz lead shift: 3 (+150ms) for native PS5/YouTube video, 0 for Chiaki capture")
    ap.add_argument("--max-seconds", type=float, default=None, help="optional cap per video for quick tests")
    ap.add_argument("--force-no-waypoint", action="store_true",
                    help="strip any cyan GPS lines and test pure Hindsight Intent + Free-Roam labeling")
    ap.add_argument("--tag", default="idm_freeroam")
    a = ap.parse_args()

    videos = []
    for inp in a.inputs:
        if os.path.isdir(inp):
            for ext in ("*.mp4", "*.mkv", "*.mov", "*.webm"):
                videos.extend(sorted(glob.glob(os.path.join(inp, ext))))
        else:
            matched = sorted(glob.glob(inp))
            videos.extend(matched if matched else [inp])
    videos = [v for v in videos if os.path.isfile(v)]
    if not videos:
        raise SystemExit("No video files matched input paths.")

    predictor = IDMPredictor(a.idm)
    all_out = []
    for vp in videos:
        all_out.extend(ingest_video(
            vp, predictor, a.out_dir,
            lead_ticks=a.lead_ticks,
            max_seconds=a.max_seconds,
            force_no_waypoint=a.force_no_waypoint,
            tag=a.tag,
        ))
    print(f"\nDone! Exported {len(all_out)} IDM-labeled episode(s) -> {a.out_dir}")


if __name__ == "__main__":
    main()
