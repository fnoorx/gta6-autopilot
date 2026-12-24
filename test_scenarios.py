"""
test_scenarios.py - Automated real-GTA 6 regression test suite (zero sim-to-real gap).

Replays pinned historical GTA 6 frames, episodes, and edge cases directly through the REAL
production code (`drive_test.py`, `perception.py`, `controller.py`, `policy.py`) and grades
every critical safety & behavioral invariant with deterministic PASS/FAIL assertions:

  Suite A (GPS & car_yaw):   dark/bright road yaw lock, 720p chevron match, one-way damping
  Suite B (CIPO Perception): must-brake safety catches (head-on, parked van, cut-in, stopped car)
                             AND must-not-brake adjacent-lane/side-semi anti-freeze checks
  Suite C (Controller):      low-speed creep brake, sustained high-speed brake, anti-reverse, stuck flag
  Suite D (Neural Policy):   empty left-turn anti-stall, open-road cruise, slow behind traffic,
                             sharp left/right turn commitment, and <15 ms FP16 latency budget

Usage:
    python test_scenarios.py
    python test_scenarios.py --policy data/models/policy_v2.pt
    python test_scenarios.py --fast   # CPU-only GPS + Controller suites (~2s)
"""
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import h5py
import numpy as np

from controller import DrivingController
from drive_test import (
    RouteInfo,
    _apply_car_yaw_damping,
    detect_player,
    estimate_player_yaw,
    minimap_crop,
)
from perception import PerceptionResult


def _find_session(prefix):
    """Locate a recorded session directory by its 6-digit timestamp prefix."""
    matches = sorted(glob.glob(os.path.join("data", "recordings", "sessions", "*", f"{prefix}_*")))
    return matches[-1] if matches else None


def _read_session_game_frames(sess_dir, frame_indices):
    """Extract RGB game viewports + trace rows for specific frames from a session MP4."""
    trace_path = os.path.join(sess_dir, "trace.csv")
    mp4_path = os.path.join(sess_dir, "session.mp4")
    rows = list(csv.DictReader(open(trace_path, "r", newline="")))
    cap = cv2.VideoCapture(mp4_path)
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    # Match drive_test.py Drive Debug layout: 600x292 canvas has left game viewport at y=56..279, x=0..396.
    if vh <= 320:
        gx0, gy0, gx1, gy1 = 0, 56, 396, 279
        mx0, my0, mx1, my1 = 412, 62, 592, 170
    else:
        gx0, gy0, gx1, gy1 = 0, 68, int(vw * 0.66), vh - 8
        mx0, my0, mx1, my1 = int(vw * 0.68), 68, vw - 8, int(vh * 0.55)

    out = []
    for fidx in frame_indices:
        fi = min(max(0, int(fidx)), len(rows) - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok:
            continue
        game_rgb = cv2.cvtColor(bgr[gy0:gy1, gx0:gx1], cv2.COLOR_BGR2RGB)
        mm_rgb = cv2.cvtColor(bgr[my0:my1, mx0:mx1], cv2.COLOR_BGR2RGB)
        out.append((fi, rows[fi], game_rgb, mm_rgb))
    cap.release()
    return out


class ScenarioRunner:
    """Collects PASS/FAIL/SKIP outcomes and prints a clean CI-style summary table."""

    def __init__(self):
        self.results = []  # list of (suite, name, status, detail)

    def check(self, suite, name, cond, detail):
        status = "PASS" if cond else "FAIL"
        self.results.append((suite, name, status, detail))
        mark = "[PASS]" if cond else "[FAIL]"
        print(f"  {mark} {name:38s} | {detail}")

    def skip(self, suite, name, reason):
        self.results.append((suite, name, "SKIP", reason))
        print(f"  [SKIP] {name:38s} | {reason}")


def run_suite_gps_yaw(runner):
    """Suite A: Verify calibrated GTA 6 car_yaw accuracy on 720p + dark/bright episode roads."""
    print("\n=== Suite A: Minimap GPS & car_yaw ===")

    # A1. Live full-res 720p crop_full.png calibration (+44 deg car parked angle)
    if os.path.exists("crop_full.png"):
        rgb = cv2.cvtColor(cv2.imread("crop_full.png"), cv2.COLOR_BGR2RGB)
        mm = minimap_crop(rgb)
        p = detect_player(mm)
        deg, sc = estimate_player_yaw(mm, p) if p is not None else (None, 0.0)
        ok = (deg is not None) and (sc >= 0.90) and (40.0 <= deg <= 48.0)
        runner.check("A", "crop_full_720p_chevron_lock", ok, f"deg={deg:+.2f}d sc={sc:.3f} (need +40..+48d, sc>=0.90)")
    else:
        runner.skip("A", "crop_full_720p_chevron_lock", "crop_full.png not present")

    # A2 & A3. Dark asphalt road (ep_185201) vs bright sand/city road (ep_193005) lock rate
    for tag, fname in [("dark_road_yaw_lock_ep185201", "ep_20261214_185201.h5"),
                       ("bright_road_yaw_lock_ep193005", "ep_20261214_193005.h5")]:
        ep = os.path.join("data", "episodes", fname)
        if not os.path.exists(ep):
            runner.skip("A", tag, f"{fname} missing")
            continue
        with h5py.File(ep, "r") as f:
            mms = f["minimap"][:]
        scs = []
        for k in range(0, len(mms), 25):
            p = detect_player(mms[k])
            if p is not None:
                _, sc = estimate_player_yaw(mms[k], p)
                scs.append(sc)
        lock_pct = 100.0 * float(np.mean(np.array(scs) >= 0.78)) if scs else 0.0
        med_sc = float(np.median(scs)) if scs else 0.0
        runner.check("A", tag, lock_pct >= 95.0, f"lock={lock_pct:.1f}% med_sc={med_sc:.3f} (need >=95%)")

    # A4. One-way damping math: unwinds same-sign lag, never flips sign or injects opposite error
    h_turn = _apply_car_yaw_damping(-58.0, -55.0)
    h_clamp = _apply_car_yaw_damping(-20.0, -35.0)
    h_opp = _apply_car_yaw_damping(+4.0, -6.0)
    ok = (abs(h_turn - (-3.0)) < 1e-6) and (abs(h_clamp - 0.0) < 1e-6) and (abs(h_opp - 4.0) < 1e-6)
    runner.check("A", "car_yaw_damping_one_way", ok,
                 f"turn={h_turn:+.1f}d clamp={h_clamp:+.1f}d opp={h_opp:+.1f}d")


def run_suite_cipo(runner):
    """Suite B: Replay real historical crash & adjacent-lane scenes through live Perception."""
    print("\n=== Suite B: YOLO11n + Progressive CIPO Safety & Anti-False-Brake ===")
    from perception import Perception, forward_corridor, is_box_in_cipo_path

    # B0. Direct production CIPO geometry invariants (exact recorded boxes, immune to MP4 debug lines)
    fw, fh = 1280, 720
    # 175702 head-on oncoming sedan (cx=0.50, y2=0.59, w=0.11) while steering right S=+0.28 -> MUST HIT!
    c_175702 = forward_corridor(fw, fh, heading_deg=14.0, bend_deg=0.0, steer=0.28)
    b_headon = (round(0.445 * fw), round(0.48 * fh), round(0.555 * fw), round(0.59 * fh))
    runner.check("B", "cipo_geom_headon_oncoming_175702",
                 is_box_in_cipo_path(b_headon, fw, fh, c_175702, heading_deg=14.0, steer=0.28),
                 "oncoming cx=0.50 y2=0.59 while S=+0.28 (must hit)")

    # 222205 stopped in-lane car directly ahead (cx=0.50, y2=0.56, w=0.09, S=0.0) -> MUST HIT!
    c_straight = forward_corridor(fw, fh, heading_deg=0.0, bend_deg=0.0, steer=0.0)
    b_inlane = (round(0.455 * fw), round(0.47 * fh), round(0.545 * fw), round(0.56 * fh))
    runner.check("B", "cipo_geom_inlane_stopped_222205",
                 is_box_in_cipo_path(b_inlane, fw, fh, c_straight, heading_deg=0.0, steer=0.0),
                 "in-lane cx=0.50 y2=0.56 w=0.09 (must hit)")

    # 222519 adjacent right-lane car (x1=0.54, cx=0.615, y2=0.58, S=-0.18) -> MUST NOT HIT!
    c_left = forward_corridor(fw, fh, heading_deg=-18.0, bend_deg=0.0, steer=-0.18)
    b_adj_r = (round(0.54 * fw), round(0.47 * fh), round(0.69 * fw), round(0.58 * fh))
    runner.check("B", "cipo_geom_no_false_adj_right_222519",
                 not is_box_in_cipo_path(b_adj_r, fw, fh, c_left, heading_deg=-18.0, steer=-0.18),
                 "adjacent right x1=0.54 cx=0.615 y2=0.58 while h=-18d (must NOT hit)")

    # Yaw +41d camera-lag edge case: SUV beside left rear door/spoiler (x1=0.06..0.45, y2=0.70)
    # must NOT trigger STOP, while a car directly ahead of our turned right nose (x=0.58..0.80) MUST hit!
    c_yaw41 = forward_corridor(fw, fh, heading_deg=14.0, bend_deg=0.0, steer=0.21, car_yaw=41.0)
    b_rear_suv = (round(0.06 * fw), round(0.42 * fh), round(0.45 * fw), round(0.70 * fh))
    runner.check("B", "cipo_geom_no_false_rear_suv_yaw41",
                 not is_box_in_cipo_path(b_rear_suv, fw, fh, c_yaw41, heading_deg=14.0, steer=0.21, car_yaw=41.0),
                 "rear-left SUV x2=0.45 y2=0.70 at car_yaw=+41d (must NOT hit)")
    b_turned_front = (round(0.58 * fw), round(0.46 * fh), round(0.80 * fw), round(0.70 * fh))
    runner.check("B", "cipo_geom_hit_turned_nose_yaw41",
                 is_box_in_cipo_path(b_turned_front, fw, fh, c_yaw41, heading_deg=14.0, steer=0.21, car_yaw=41.0),
                 "front-bumper threat x=0.58..0.80 y2=0.70 at car_yaw=+41d (must hit)")

    pipe = Perception()

    def _eval_scene(prefix, fidx):
        """Feed 3 consecutive real frames (f-2, f-1, f) into a clean tracker state and return cue + box."""
        sess = _find_session(prefix)
        if sess is None:
            return None
        samples = _read_session_game_frames(sess, [max(0, fidx - 2), max(0, fidx - 1), fidx])
        if not samples:
            return None
        # Reset tracker/hysteresis between unrelated scenarios so each clip is strictly independent.
        pipe.tracker._tracks.clear()
        pipe._cue = "CLEAR"
        pipe._cue_hold = 0
        res = None
        last_row = None
        for _, row, game_rgb, _ in samples:
            hdg = float(row["gps_heading"]) if row["gps_heading"] else 0.0
            bend = float(row["gps_bend"]) if row["gps_bend"] else 0.0
            steer = float(row["steer"]) if row["steer"] else 0.0
            spd = float(row["speed"]) if row["speed"] else 0.0
            # Seed VO speed to match the real recorded driving speed for exact threshold testing.
            pipe.speed_est.speed_ema = spd
            pipe.speed_est._prev_frame_ref = None
            res = pipe.step(game_rgb, heading_deg=hdg, bend_deg=bend, steer=steer)
            last_row = row
        return res, last_row

    # Full end-to-end YOLO + CIPO Must-BRAKE safety scenarios (un-obscured real recorded frames)
    must_brake = [
        ("cipo_must_brake_crossing_181325",   "181325", 356),
        ("cipo_must_brake_parked_van_181325", "181325", 828),
        ("cipo_must_brake_cutin_222429",      "222429", 584),
    ]
    for name, prefix, fidx in must_brake:
        out = _eval_scene(prefix, fidx)
        if out is None:
            runner.skip("B", name, f"session {prefix} missing")
            continue
        res, _ = out
        ok = (res.cue == "BRAKE") and (res.cipo is not None)
        runner.check("B", name, ok, f"cue={res.cue} y={res.cipo_prox_y:.2f} w={res.cipo_width:.2f} (need BRAKE)")

    # Must-NOT-BRAKE adjacent-lane / side-door anti-freeze scenarios
    must_not_brake = [
        ("cipo_no_false_right_222519_f52",   "222519", 52),
        ("cipo_no_false_right_222519_f536",  "222519", 536),
        ("cipo_no_false_right_222519_f568",  "222519", 568),
        ("cipo_no_false_left_205122_f352",   "205122", 352),
        ("cipo_no_false_left_205122_f468",   "205122", 468),
        ("cipo_no_false_semi_233851_f1670",  "233851", 1670),
    ]
    for name, prefix, fidx in must_not_brake:
        out = _eval_scene(prefix, fidx)
        if out is None:
            runner.skip("B", name, f"session {prefix} missing")
            continue
        res, _ = out
        ok = (res.cue != "BRAKE")
        runner.check("B", name, ok, f"cue={res.cue} y={res.cipo_prox_y:.2f} w={res.cipo_width:.2f} (need !=BRAKE)")


def run_suite_controller(runner):
    """Suite C: Deterministic unit tests for braking, anti-reverse, and policy stuck-check bypass."""
    print("\n=== Suite C: Controller Braking, Anti-Reverse & Safety Logic ===")

    # C1. Low-speed creep brake (222205 bug: 7 km/h into stopped car MUST brake, not coast B=0.00!)
    ctrl = DrivingController(profile="standard")
    thr, brk = ctrl._speed_control(7.0, 0.0, hard_brake=True, now=10.0)
    runner.check("C", "low_speed_creep_brake_222205", thr == 0.0 and brk >= 0.30,
                 f"7 km/h STOP_HOLD -> T={thr:.2f} B={brk:.2f} (need B>=0.30)")

    # C2. High-speed sustained brake (222429 bug: still 28 km/h after 0.6s MUST keep braking!)
    ctrl.reset()
    _, b0 = ctrl._speed_control(44.0, 0.0, hard_brake=True, now=20.0)
    _, b1 = ctrl._speed_control(28.0, 0.0, hard_brake=True, now=20.95)
    runner.check("C", "sustained_high_speed_brake_222429", b0 >= 0.50 and b1 >= 0.50,
                 f"t+0.0s B={b0:.2f}, t+0.95s @28km/h B={b1:.2f} (need B>=0.50)")

    # C3. GTA anti-reverse cutoff: once speed <= 3.5 km/h, L2 MUST release to 0.00!
    _, b_stop = ctrl._speed_control(2.0, 0.0, hard_brake=True, now=21.2)
    runner.check("C", "gta_anti_reverse_cutoff", b_stop == 0.0,
                 f"2 km/h STOP_HOLD -> B={b_stop:.2f} (need 0.00)")

    # C4. check_stuck=False in --policy mode must never fire bogus stuck/wedged while waiting at 0 km/h
    ctrl.reset()
    info = RouteInfo(player=(80, 70), target=(80, 40), heading=0.0, bend=0.0, route_len=0.6, state="TRACKING")
    perc_move = PerceptionResult(objects=[], cipo=None, corridor=None, cue="CLEAR", infer_ms=10.0, speed=20.0)
    perc_stop = PerceptionResult(objects=[], cipo=None, corridor=None, cue="CLEAR", infer_ms=10.0, speed=0.0)
    ctrl.step(info, perc_move, frame_shape=(720, 1280), in_gameplay=True, now=100.0, check_stuck=False)
    cmd_end = None
    for k in range(1, 100):  # 5.0 seconds at 0 km/h
        cmd_end = ctrl.step(info, perc_stop, frame_shape=(720, 1280), in_gameplay=True,
                            now=100.0 + k * 0.05, check_stuck=False)
    runner.check("C", "policy_check_stuck_bypass", cmd_end.state != "HOLD",
                 f"after 5s @0km/h with check_stuck=False -> state={cmd_end.state} ({cmd_end.reason})")


def run_suite_policy(runner, policy_path):
    """Suite D: Behavioral & latency assertions for a trained NeuralPolicyRunner checkpoint."""
    print(f"\n=== Suite D: Neural Policy Behavioral Scenarios ({os.path.basename(policy_path)}) ===")
    if not os.path.exists(policy_path):
        runner.skip("D", "policy_load", f"{policy_path} not found")
        return

    from policy import NeuralPolicyRunner
    pol = NeuralPolicyRunner(policy_path)

    def _query(prefix, fidx, hdg, bend, yaw, cur_spd):
        sess = _find_session(prefix)
        if sess is None:
            return None
        samples = _read_session_game_frames(sess, [fidx])
        if not samples:
            return None
        _, _, game_rgb, mm_rgb = samples[0]
        pol.reset()
        out = None
        for _ in range(7):
            out = pol.step(game_rgb, mm_rgb, heading_deg=hdg, bend_deg=bend, car_yaw_deg=yaw, speed_kmh=cur_spd)
        return out

    # D1. Empty left turn at 0 km/h (225326 f543): must NOT stall (v3: tgt_spd >= 20; v1/v2: T >= 0.15)
    out = _query("225326", 543, -4.0, -24.0, -8.0, 0.0)
    if out is not None:
        if out.target_speed is not None:
            ok = (out.target_speed >= 20.0) and (out.steer <= -0.10)
            detail = f"S={out.steer:+.2f} tgt_spd={out.target_speed:.1f} km/h (need S<=-0.10, tgt>=20)"
        else:
            ok = (out.throttle >= 0.15) and (out.steer <= -0.10)
            detail = f"S={out.steer:+.2f} T={out.throttle:.2f} (need S<=-0.10, T>=0.15)"
        runner.check("D", "policy_empty_left_turn_no_stall", ok, detail)
    else:
        runner.skip("D", "policy_empty_left_turn_no_stall", "session 225326 missing")

    # D2. Open boulevard straightaway (225326 f90): brisk desired speed & calm straight steering
    out = _query("225326", 90, -3.7, 2.7, 0.0, 0.0)
    if out is not None:
        if out.target_speed is not None:
            ok = (out.target_speed >= 40.0) and (abs(out.steer) <= 0.22)
            detail = f"S={out.steer:+.2f} tgt_spd={out.target_speed:.1f} km/h (need |S|<=0.22, tgt>=40)"
        else:
            ok = (out.throttle >= 0.35) and (abs(out.steer) <= 0.22)
            detail = f"S={out.steer:+.2f} T={out.throttle:.2f} (need |S|<=0.22, T>=0.35)"
        runner.check("D", "policy_open_boulevard_cruise", ok, detail)
    else:
        runner.skip("D", "policy_open_boulevard_cruise", "session 225326 missing")

    # D3. Stopped behind red-light car (220804 f238): must drop desired speed sharply below open road
    out = _query("220804", 238, -7.0, 0.0, 0.0, 0.0)
    if out is not None:
        if out.target_speed is not None:
            ok = out.target_speed <= 22.0
            detail = f"tgt_spd={out.target_speed:.1f} km/h (need <=22 km/h behind stopped car)"
        else:
            ok = out.throttle <= 0.25
            detail = f"T={out.throttle:.2f} (need <=0.25 behind stopped car)"
        runner.check("D", "policy_slow_behind_traffic_220804", ok, detail)
    else:
        runner.skip("D", "policy_slow_behind_traffic_220804", "session 220804 missing")

    # D4. Sharp left turn commitment (225326 f1358, h=-44d): decisive left steer, never wrong-way
    out = _query("225326", 1358, -44.0, 0.0, -8.0, 10.0)
    if out is not None:
        runner.check("D", "policy_sharp_left_commit_225326", out.steer <= -0.25,
                     f"S={out.steer:+.2f} at h=-44d (need <=-0.25)")
    else:
        runner.skip("D", "policy_sharp_left_commit_225326", "session 225326 missing")

    # D5. Sharp right turn commitment (233734 f188, h=+76d): decisive right steer, never wrong-way
    out = _query("233734", 188, 76.0, 0.0, 0.0, 10.0)
    if out is not None:
        runner.check("D", "policy_sharp_right_commit_233734", out.steer >= 0.25,
                     f"S={out.steer:+.2f} at h=+76d (need >=+0.25)")
    else:
        runner.skip("D", "policy_sharp_right_commit_233734", "session 233734 missing")

    # D6. Single-frame GPU latency budget (<15 ms so YOLO + Policy stays comfortably inside 50 ms tick)
    sess = _find_session("225326")
    if sess is not None:
        _, _, g, m = _read_session_game_frames(sess, [90])[0]
        ms_list = [pol.step(g, m, heading_deg=0.0, speed_kmh=30.0).infer_ms for _ in range(15)]
        med_ms = float(np.median(ms_list))
        runner.check("D", "policy_fp16_latency_budget", med_ms < 15.0,
                     f"median={med_ms:.2f} ms (need <15.0 ms)")


def main():
    ap = argparse.ArgumentParser(description="Automated real-GTA 6 scenario regression test suite")
    ap.add_argument("--policy", default=os.path.join("data", "models", "policy_v3.pt"),
                    help="checkpoint path to test in Suite D")
    ap.add_argument("--fast", action="store_true", help="run CPU-only GPS & Controller suites (~2s)")
    a = ap.parse_args()

    t0 = time.perf_counter()
    runner = ScenarioRunner()
    run_suite_gps_yaw(runner)
    run_suite_controller(runner)
    if not a.fast:
        run_suite_cipo(runner)
        run_suite_policy(runner, a.policy)

    n_pass = sum(1 for _, _, s, _ in runner.results if s == "PASS")
    n_fail = sum(1 for _, _, s, _ in runner.results if s == "FAIL")
    n_skip = sum(1 for _, _, s, _ in runner.results if s == "SKIP")
    dt = time.perf_counter() - t0
    print(f"\n{'=' * 72}")
    print(f"SUMMARY: {n_pass} PASS | {n_fail} FAIL | {n_skip} SKIP  ({dt:.1f}s)")
    print(f"{'=' * 72}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
