"""
road.py - Milestone 3: Lightweight drivable-area and lane segmentation using YOLOP (FP16).

Loads pretrained YOLOP (trained on BDD100K US highways/cities) to predict both:
  1. Drivable road area (`da_mask`) — acts as an off-road / cone / barrier guardrail.
  2. Lane markings (`ll_mask`) — traces the ego lane in real 3D camera perspective.

Fits a smooth quadratic centerline strictly ahead of the hood/car so the overlay can draw
a real road-hugging planned path and Milestone 4 can combine lane-keeping with GPS turns.
Runs at 10 Hz (every 2nd tick by default) so YOLO11n + YOLOP stay within the 50 ms budget.
"""
from dataclasses import dataclass
import math
import time
import warnings

import cv2
import numpy as np


# Standard ImageNet mean/std expected by pretrained YOLOP.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass
class RoadResult:
    """Output of one road-segmentation + Lane/GPS path-fusion update."""
    drivable_mask: np.ndarray              # (H, W) uint8 binary mask (1 = drivable asphalt)
    lane_mask: np.ndarray                  # (H, W) uint8 binary mask (1 = lane line)
    centerline: list[tuple[int, int]]      # fused Lane+GPS planned path [(x, y), ...] ahead of hood
    lane_offset: float | None              # lateral lane center offset (-1 left .. +1 right, 0 = centered)
    planned_steer: float                   # fused steering command (-1..+1) combining lanes + GPS route
    drivable_ratio: float                  # fraction of forward road band marked drivable (0..1)
    infer_ms: float                        # YOLOP GPU inference time in milliseconds
    dual_edge: bool = False                # True when BOTH left & right lane boundaries bracket the ego lane
    vp: tuple[float, float] = (0.50, 0.45) # live smoothed horizon vanishing point (vp_x/W, vp_y/H)


def _fit_lane_edge(ys, xs, min_pts=5):
    """Fit a robust 1st-degree line x(y) = m*y + b to one side's lane-marking pixels.

    Uses a simple 2-pass trimmed linear fit (drops outliers >10 px from initial line)
    so stray dots in adjacent lanes never pull the lane boundary into a fishhook.
    """
    if len(ys) < min_pts:
        return None
    y_arr = np.asarray(ys, dtype=np.float32)
    x_arr = np.asarray(xs, dtype=np.float32)
    if (y_arr.max() - y_arr.min()) < 10.0:
        return None
    poly = np.poly1d(np.polyfit(y_arr, x_arr, 1))
    # Reject outliers (e.g. a second outer lane line) and refit cleanly on inliers.
    inliers = np.abs(x_arr - poly(y_arr)) <= 12.0
    if int(np.sum(inliers)) >= min_pts:
        poly = np.poly1d(np.polyfit(y_arr[inliers], x_arr[inliers], 1))
    return poly


def estimate_lane_geometry(da_mask, ll_mask, chase_cam=True):
    """Estimate the ego lane's near offset, far vanishing direction, and edge confidence.

    Returns (lane_offset_near, lane_offset_far, dual_edge, drivable_ratio):
      - lane_offset_near (-1..+1): lateral lane center just ahead of the hood (y=0.58)
      - lane_offset_far  (-1..+1): where the visible lane lines actually head at the horizon (y=0.46)
      - dual_edge        (bool):   True only when BOTH left and right lane edges bracket a valid lane;
                                   False when guessing from a single curb/stripe (low confidence).
    """
    mh, mw = da_mask.shape[:2]
    y_scan_bot = int(mh * 0.86)
    y_scan_top = int(mh * 0.48)

    # Measure drivable asphalt outside the ego-car silhouette (in chase cam the car roof leaves
    # a dark hole in y=0.52..0.60, whereas the road strips beside the car stay cleanly painted).
    if chase_cam:
        left_da = da_mask[int(mh * 0.62):int(mh * 0.78), int(mw * 0.14):int(mw * 0.35)]
        right_da = da_mask[int(mh * 0.62):int(mh * 0.86), int(mw * 0.65):int(mw * 0.86)]
        l_rat = float(np.mean(left_da > 0)) if left_da.size else 0.0
        r_rat = float(np.mean(right_da > 0)) if right_da.size else 0.0
        drivable_ratio = max(l_rat, r_rat)
    else:
        fwd_band = da_mask[int(mh * 0.52):int(mh * 0.82), int(mw * 0.25):int(mw * 0.75)]
        drivable_ratio = float(np.mean(fwd_band > 0)) if fwd_band.size else 0.0

    cx_mid = mw * 0.5
    left_ys, left_xs = [], []
    right_ys, right_xs = [], []
    for y in range(y_scan_top, y_scan_bot, 2):
        ll_xs = np.nonzero(ll_mask[y, :])[0]
        if len(ll_xs) == 0:
            continue
        # Only inspect realistic ego-lane boundaries on each side of car center.
        l_cands = ll_xs[(ll_xs < cx_mid - mw * 0.04) & (ll_xs > cx_mid - mw * 0.36)]
        r_cands = ll_xs[(ll_xs > cx_mid + mw * 0.04) & (ll_xs < cx_mid + mw * 0.36)]
        if len(l_cands):
            left_ys.append(y)
            left_xs.append(int(l_cands[-1]))
        if len(r_cands):
            right_ys.append(y)
            right_xs.append(int(r_cands[0]))

    left_poly = _fit_lane_edge(left_ys, left_xs)
    right_poly = _fit_lane_edge(right_ys, right_xs)

    y_near, y_far = float(mh * 0.58), float(mh * 0.46)
    near_x, far_x = None, None
    dual_edge = False
    vp_raw = None
    if left_poly is not None and right_poly is not None:
        lx_n, rx_n = float(left_poly(y_near)), float(right_poly(y_near))
        lx_f, rx_f = float(left_poly(y_far)), float(right_poly(y_far))
        w_n, w_f = rx_n - lx_n, rx_f - lx_f
        if mw * 0.08 <= w_n <= mw * 0.36 and mw * 0.02 <= w_f <= w_n * 1.15:
            # True single-lane bracket: center cleanly between both lane lines.
            near_x = 0.5 * (lx_n + rx_n)
            far_x = 0.5 * (lx_f + rx_f)
            dual_edge = True
        elif mw * 0.36 < w_n <= mw * 0.62 and mw * 0.02 <= w_f <= w_n * 1.15:
            # Full 2-lane road (YOLOP missed center yellow line and found both outer shoulders):
            # hug the RIGHT half (right-hand driving) instead of straddling into oncoming traffic!
            near_x = rx_n - mw * 0.13
            far_x = rx_f - mw * 0.055
            dual_edge = True
        if dual_edge:
            # Intersect left & right fitted lane lines to measure the live road horizon (vp_x, vp_y),
            # automatically adapting to camera height (Medium/High), hills, and curve vanishing shift.
            m1, b1 = float(left_poly.coeffs[0]), float(left_poly.coeffs[1])
            m2, b2 = float(right_poly.coeffs[0]), float(right_poly.coeffs[1])
            if (m2 - m1) >= 0.30:  # lines genuinely converge upward
                vy = (b2 - b1) / (m1 - m2)
                vx = m1 * vy + b1
                vx_n, vy_n = vx / max(1, mw), vy / max(1, mh)
                if 0.34 <= vx_n <= 0.66 and 0.34 <= vy_n <= 0.54:
                    vp_raw = (float(vx_n), float(vy_n))
    elif left_poly is not None or right_poly is not None:
        # Single visible lane edge: offset inward by perspective half-lane width (wider near, narrower far).
        # Kept as low-confidence (dual_edge=False) so a noisy bridge curb cannot override GPS.
        if left_poly is not None:
            cand_n = float(left_poly(y_near)) + mw * 0.13
            cand_f = float(left_poly(y_far)) + mw * 0.055
        else:
            cand_n = float(right_poly(y_near)) - mw * 0.13
            cand_f = float(right_poly(y_far)) - mw * 0.055
        if abs(cand_n - cx_mid) <= mw * 0.18 and abs(cand_f - cx_mid) <= mw * 0.28:
            near_x, far_x = cand_n, cand_f

    if near_x is None or far_x is None:
        return None, None, False, drivable_ratio, vp_raw

    off_near = float(np.clip((near_x - cx_mid) / (mw * 0.20), -1.0, 1.0))
    off_far = float(np.clip((far_x - cx_mid) / (mw * 0.22), -1.0, 1.0))
    return off_near, off_far, dual_edge, drivable_ratio, vp_raw


def estimate_drivable_guardrail(da_mask, dual_edge=False, lane_offset=None):
    """Use YOLOP's green drivable mask as an off-road / curb guardrail when leaving asphalt.

    Returns a steering nudge in [-0.35..+0.35] ONLY when straight ahead of the hood is running
    out of drivable asphalt (`ahead_r < 0.12`), one side is off-road (`< 0.10`), and the other
    side has a contiguous car-width (>= 0.24 frame width) expanse of green asphalt.
    Stays 0.0 on normal 2-way roads so oncoming asphalt never pulls the car out of its lane.
    """
    if da_mask is None:
        return 0.0
    if dual_edge and lane_offset is not None and abs(lane_offset) < 0.30:
        return 0.0  # comfortably centered inside two valid lane lines; don't interfere

    mh, mw = da_mask.shape[:2]
    # Mask out the bottom-left GTA minimap corner before measuring drivable pixels.
    ahead = da_mask[int(mh * 0.50):int(mh * 0.62), int(mw * 0.38):int(mw * 0.62)]
    left_strip = da_mask[int(mh * 0.58):int(mh * 0.78), int(mw * 0.08):int(mw * 0.38)]
    right_strip = da_mask[int(mh * 0.58):int(mh * 0.80), int(mw * 0.62):int(mw * 0.92)]

    ahead_r = float(np.mean(ahead > 0)) if ahead.size else 0.0
    left_r = float(np.mean(left_strip > 0)) if left_strip.size else 0.0
    right_r = float(np.mean(right_strip > 0)) if right_strip.size else 0.0

    # Require genuine edge/off-road situation: dead ahead AND one side off-road.
    if ahead_r >= 0.12 or min(left_r, right_r) >= 0.10:
        return 0.0

    # Measure widest contiguous green asphalt span on each side to ensure our car fits there.
    band = da_mask[int(mh * 0.56):int(mh * 0.76), :]
    col_occ = np.mean(band > 0, axis=0) >= 0.30

    def _max_span_norm(slice_1d):
        best, cur = 0, 0
        for v in slice_1d:
            if v:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best / max(1, mw)

    left_w = _max_span_norm(col_occ[: mw // 2])
    right_w = _max_span_norm(col_occ[mw // 2 :])

    strength = float(np.clip((0.12 - ahead_r) / 0.12, 0.25, 1.0))
    if right_r >= 0.45 and right_w >= 0.24 and right_r > left_r + 0.20:
        return float(0.35 * strength * np.clip(right_r / 0.55, 0.4, 1.0))
    if left_r >= 0.45 and left_w >= 0.24 and left_r > right_r + 0.20:
        return float(-0.35 * strength * np.clip(left_r / 0.55, 0.4, 1.0))
    return 0.0


def _expo_gps_steer(eff_h):
    """Nonlinear (expo) steering curve separating gentle lane shifts from crisp 90-deg turns.

    A linear gain forces a bad trade-off: either lane shifts (10..25 deg) are way too twitchy
    or real intersections (40..78 deg) don't turn enough. This progressive curve stays flat and
    calm for lane keeping (0..25 deg -> 0.00..0.22), then ramps into decisive lock (48..78 deg
    -> 0.60..0.82) so tight city 90-deg turns stay inside the intersection.
    """
    ah = abs(eff_h)
    mag = float(np.interp(ah, [0.0, 12.0, 25.0, 35.0, 48.0, 62.0, 78.0],
                              [0.0, 0.09, 0.22, 0.40, 0.60, 0.74, 0.82]))
    return mag if eff_h >= 0.0 else -mag


def plan_fused_path(frame_w, frame_h, lane_offset=None, lane_far=None,
                    heading_deg=0.0, bend_deg=0.0, dual_edge=True, chase_cam=True,
                    da_guard_steer=0.0, steps=10):
    """Fuse near-term camera lane geometry with GPS route intent into one planned path.

    Two cleanly separated steering regimes:
      1. Lane keeping / lane shifts / gentle bridges (|h| < 32 deg and not entering a sharp corner):
         flat expo GPS (<=0.25) + strong 2L orange lane authority (65% -> 40%) prevents wall-slams
         and left-right swinging.
      2. Real intersection turns (|h| >= 32 deg or same-sign corner >= 36 deg):
         progressive expo GPS unlocks full turn lock (up to +-0.82), and straight-ahead lane lines
         or drivable guardrails never dilute or pull *against* the active turn direction.
      3. Opposite-sign pre-turn guard: if `heading` and a sharp upcoming `bend` (|b| >= 30 deg)
         point opposite ways (e.g. car in left lane while cyan line sits in right lane before a
         90-deg left turn), suppress the wrong-way heading swerve so the car enters the corner
         straight and on-line instead of darting toward the outside curb.
    """
    h = heading_deg or 0.0
    b = bend_deg or 0.0
    same_sign_bend = (h * b) > 0.0
    opp_sharp_bend = (h * b) < 0.0 and abs(b) >= 30.0 and abs(h) <= 42.0
    if abs(h) > 105.0:
        gps_steer = 0.0
    elif opp_sharp_bend:
        # Suppress wrong-way lane-offset headings right before a sharp turn in the opposite direction.
        damp = float(np.clip(1.0 - (abs(b) - 26.0) / 18.0, 0.0, 1.0))
        eff_h = h * damp
        gps_steer = _expo_gps_steer(eff_h)
    else:
        # Anticipate sharp upcoming junctions only when turning the same way (or nearly straight).
        if (same_sign_bend or abs(h) < 12.0) and abs(b) >= 24.0:
            eff_h = h + 0.30 * b
        else:
            eff_h = h
        gps_steer = _expo_gps_steer(eff_h)

    has_lanes = lane_offset is not None and lane_far is not None
    turn_angle = max(abs(h), abs(b), abs(h) + 0.60 * abs(b)) if same_sign_bend else max(abs(h), abs(b))
    intersection_turn = (not opp_sharp_bend) and (
        abs(h) >= 32.0 or (same_sign_bend and abs(h) >= 20.0 and turn_angle >= 36.0)
    )

    if not has_lanes:
        # No lane markings visible: fall back smoothly to expo GPS heading.
        planned_steer = gps_steer
        far_target_norm = gps_steer * 1.15
    elif intersection_turn:
        # Active 90-deg intersection turn: GPS leads cleanly. Never dilute GPS lock by 15% when
        # straight-ahead lane lines oppose the turn (or once deep into a >=42 deg corner).
        lane_steer = float(np.clip(lane_offset * 0.30 + lane_far * 0.20, -0.35, 0.35))
        if abs(h) >= 42.0 or (lane_steer * gps_steer) <= 0.0:
            planned_steer = gps_steer
            far_target_norm = gps_steer
        else:
            planned_steer = 0.85 * gps_steer + 0.15 * lane_steer
            far_target_norm = 0.85 * gps_steer + 0.15 * lane_steer
    elif dual_edge:
        # Lane-keeping & curved bridges: trust 2L orange lane lines (65% up to 18 deg, easing
        # smoothly to 40% by 34 deg) while calm expo GPS gently guides lane position.
        ramp = float(np.clip((abs(h) - 18.0) / 16.0, 0.0, 1.0))
        gps_w = 0.35 + 0.25 * ramp
        lane_w = 1.0 - gps_w
        lane_steer = float(np.clip(lane_offset * 0.30 + lane_far * 0.25, -0.35, 0.35))
        planned_steer = lane_w * lane_steer + gps_w * gps_steer
        far_target_norm = lane_w * lane_far + gps_w * (gps_steer * 1.15)
    else:
        # Single edge only (bridge/curb): low confidence -> cap lane nudge and let GPS (80%) lead.
        lane_steer = float(np.clip(lane_offset * 0.25 + lane_far * 0.15, -0.20, 0.20))
        planned_steer = 0.20 * lane_steer + 0.80 * gps_steer
        far_target_norm = 0.20 * lane_steer + 0.80 * (gps_steer * 1.15)

    # Add drivable-mask guardrail when heading off-road, but never fight an active >=30 deg GPS turn.
    if da_guard_steer != 0.0 and not (abs(h) >= 30.0 and da_guard_steer * gps_steer < 0.0):
        planned_steer += da_guard_steer
        far_target_norm += da_guard_steer * 1.1

    planned_steer = float(np.clip(planned_steer, -0.82, 0.82))

    # Build a smooth perspective curve starting strictly ahead of the front hood up to the horizon.
    _, pts, _, _ = project_ground_ribbon(
        frame_w, frame_h, planned_steer, bend_deg=b, chase_cam=chase_cam
    )
    return pts, planned_steer


def project_ground_ribbon(frame_w, frame_h, steer, bend_deg=0.0, chase_cam=True,
                          arc_len_m=26.0, steps=22, half_w_m=0.68, vp=None):
    """Project a true 3D flat-ground bicycle-model path ribbon onto GTA 6's road plane.

    Empirically calibrated against recorded GTA 6 driving telemetry (`R ~ 18-30 m` in city turns).
    When `vp=(vp_x_norm, vp_y_norm)` from live dual-lane intersection is supplied, anchors the
    perspective horizon to the real road horizon so the ribbon auto-adapts to camera height
    (`Medium` vs `High`), hills, and curves instead of floating or cutting through buildings.
    Returns `(poly_pts, center_pts, left_pts, right_pts)` in pixel coordinates.
    """
    vp_x_n = 0.50 if vp is None else float(np.clip(vp[0], 0.40, 0.60))
    vp_y_n = (0.465 if chase_cam else 0.46) if vp is None else float(np.clip(vp[1] + 0.02, 0.38, 0.54))
    u0 = frame_w * (0.50 + (vp_x_n - 0.50) * 0.35)  # subtle live curve-horizon lean
    v0 = frame_h * vp_y_n
    fx = frame_w * 0.72
    fy_h = frame_h * (1.68 if chase_cam else 1.35)
    z_front = 13.0 if chase_cam else 4.0  # strictly ahead of ego front hood on flat asphalt

    # Empirically calibrated GTA curvature (1/meters): gentle at small lane steers (|S|=0.10 ->
    # R~200m, ~1.4m lateral over 24m) and curving smoothly into city corners (|S|=0.80 -> R~11.5m).
    s = float(np.clip(steer, -0.85, 0.85))
    as_ = abs(s)
    k_mag = float(np.interp(as_, [0.0, 0.15, 0.35, 0.60, 0.82], [0.0, 0.007, 0.024, 0.055, 0.088]))
    kappa0 = k_mag if s >= 0.0 else -k_mag
    kappa_far = kappa0 + float(np.clip((bend_deg or 0.0) * 0.0007, -0.03, 0.03))

    ds = arc_len_m / steps
    x, z_fwd, theta = 0.0, 0.0, 0.0
    center_pts, left_pts, right_pts = [], [], []

    for i in range(steps + 1):
        frac = i / steps
        if i > 0:
            k = kappa0 * (1.0 - 0.35 * frac) + kappa_far * (0.35 * frac)
            theta_mid = theta + 0.5 * k * ds
            x += ds * math.sin(theta_mid)
            z_fwd += ds * math.cos(theta_mid)
            theta += k * ds
            if abs(theta) > math.radians(80.0):
                break  # stop cleanly once arc turns sideways onto the cross-street

        z_c = z_front + z_fwd
        if z_c <= 2.0:
            continue
        # Ground-plane normal perpendicular to arc tangent keeps ribbon flat around 90-deg corners.
        nx, nz = math.cos(theta), -math.sin(theta)
        xl, zl = x - half_w_m * nx, z_c - half_w_m * nz
        xr, zr = x + half_w_m * nx, z_c + half_w_m * nz
        if zl <= 2.0 or zr <= 2.0:
            continue

        uc, vc = round(u0 + fx * (x / z_c)), round(v0 + fy_h / z_c)
        ul, vl = round(u0 + fx * (xl / zl)), round(v0 + fy_h / zl)
        ur, vr = round(u0 + fx * (xr / zr)), round(v0 + fy_h / zr)
        center_pts.append((uc, vc))
        left_pts.append((ul, vl))
        right_pts.append((ur, vr))

    poly_pts = left_pts + list(reversed(right_pts))
    return poly_pts, center_pts, left_pts, right_pts


def project_gps_ground_ribbon(frame_w, frame_h, gps_pts, chase_cam=True, half_w_m=0.72):
    """Project the real multi-point top-down minimap GPS polyline directly onto 3D asphalt.

    Maps each ordered minimap GPS waypoint `(dx_h, dz_h)` (relative to the player arrow in
    minimap-height fractions) onto the flat ground plane in meters ahead of the car, then
    projects the full S-curve / chicane / upcoming intersection turn through the calibrated
    chase-cam pinhole model (`v0=0.475*H`, `fx=0.72*W`, `fy*H_cam=1.68*H`).
    Returns `(poly_pts, center_pts, left_pts, right_pts)` in pixel coordinates.
    """
    if not gps_pts or len(gps_pts) < 2:
        return [], [], [], []
    u0 = frame_w * 0.50
    v0 = frame_h * (0.475 if chase_cam else 0.46)
    fx = frame_w * 0.72
    fy_h = frame_h * (1.68 if chase_cam else 1.35)
    z_front = 10.5 if chase_cam else 4.0

    # Minimap ground scale (~68 m forward, ~46 m lateral per minimap height in city zoom).
    # Ease smoothly from car center (0 m) into the GPS centerline over the first 10 m forward
    # so the ribbon always emerges cleanly from the car's nose instead of jumping off the fender.
    x_scale, z_scale = 46.0, 68.0
    m_pts = []
    for i, (dx_h, dz_h) in enumerate(gps_pts):
        zm = max(0.0, dz_h * z_scale)
        ease = float(np.clip(zm / 10.0, 0.0, 1.0))
        xm = dx_h * x_scale * ease
        m_pts.append((0.0, 0.0) if i == 0 else (xm, zm))

    # Subdivide segments 3x for silky perspective rails around bends and S-curves.
    dense = []
    for i in range(len(m_pts) - 1):
        x0, z0 = m_pts[i]
        x1, z1 = m_pts[i + 1]
        for sub in range(3):
            t = sub / 3.0
            dense.append((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t))
    dense.append(m_pts[-1])

    center_pts, left_pts, right_pts = [], [], []
    for i, (xm, zm) in enumerate(dense):
        z_c = z_front + zm
        i0 = max(0, i - 1)
        i1 = min(len(dense) - 1, i + 1)
        tx = dense[i1][0] - dense[i0][0]
        tz = dense[i1][1] - dense[i0][1]
        tlen = math.hypot(tx, tz)
        if tlen < 1e-4:
            continue
        nx, nz = tz / tlen, -tx / tlen  # right-hand normal perpendicular to path on flat ground
        xl, zl = xm - half_w_m * nx, z_c - half_w_m * nz
        xr, zr = xm + half_w_m * nx, z_c + half_w_m * nz
        if zl <= 3.0 or zr <= 3.0:
            continue
        uc, vc = round(u0 + fx * (xm / z_c)), round(v0 + fy_h / z_c)
        ul, vl = round(u0 + fx * (xl / zl)), round(v0 + fy_h / zl)
        ur, vr = round(u0 + fx * (xr / zr)), round(v0 + fy_h / zr)
        center_pts.append((uc, vc))
        left_pts.append((ul, vl))
        right_pts.append((ur, vr))

    poly_pts = left_pts + list(reversed(right_pts))
    return poly_pts, center_pts, left_pts, right_pts


def score_ground_arc_on_mask(free_mask, steer, bend_deg=0.0, chase_cam=True, vp=None):
    """Return fraction [0..1] of a candidate 3D ground arc (5..16 m ahead) landing on free asphalt."""
    mh, mw = free_mask.shape[:2]
    vp_y_n = (0.475 if chase_cam else 0.46) if vp is None else float(np.clip(vp[1] + 0.02, 0.38, 0.54))
    u0, v0 = mw * 0.50, mh * vp_y_n
    fx, fy_h = mw * 0.72, mh * (1.68 if chase_cam else 1.35)
    z0 = 5.2 if chase_cam else 3.2
    kappa0 = float(np.clip(steer, -0.85, 0.85)) * 0.125
    kappa_far = kappa0 + float(np.clip((bend_deg or 0.0) * 0.0012, -0.05, 0.05))

    steps = 12
    ds = 11.5 / steps
    x, z_fwd, theta = 0.0, 0.0, 0.0
    hits, total = 0.0, 0.0
    for i in range(1, steps + 1):
        frac = i / steps
        k = kappa0 * (1.0 - 0.35 * frac) + kappa_far * (0.35 * frac)
        tm = theta + 0.5 * k * ds
        x += ds * math.sin(tm)
        z_fwd += ds * math.cos(tm)
        theta += k * ds
        z_c = z0 + z_fwd
        nx, nz = math.cos(theta), -math.sin(theta)
        w_pt = 1.3 - 0.4 * frac
        for off in (-0.70, 0.0, 0.70):
            px_m, pz_m = x + off * nx, z_c + off * nz
            if pz_m <= 2.0:
                continue
            u, v = round(u0 + fx * (px_m / pz_m)), round(v0 + fy_h / pz_m)
            # Ignore points hidden directly behind the chase-cam ego car's dark roof/body.
            if chase_cam and (0.37 * mw <= u <= 0.63 * mw) and (v >= 0.60 * mh):
                continue
            total += w_pt
            if 0 <= u < mw and 0 <= v < mh and free_mask[v, u] > 0:
                hits += w_pt
    return (hits / total) if total > 0 else 0.0


def refine_steer_on_mask(da_mask, base_steer, heading_deg=0.0, bend_deg=0.0,
                         dual_edge=False, lane_offset=None, vehicle_boxes=None,
                         frame_w=0, frame_h=0, chase_cam=True, vp=None):
    """Keep the 3D ground-projected path on YOLOP's green drivable asphalt (and off vehicles).

    When `base_steer`'s projected ground ribbon already lands >= 62% on free green asphalt (or
    we're cleanly centered inside straight 2L orange lanes), returns `base_steer` untouched.
    Otherwise searches candidate arcs to find the closest steering angle whose ground ribbon
    stays on drivable asphalt and clears detected vehicle boxes, preventing late turns off the
    road or into parked cars.
    """
    if da_mask is None:
        return base_steer
    h = heading_deg or 0.0
    b = bend_deg or 0.0
    # Stay hands-off on straight 2-lane roads when cleanly centered between both orange lines.
    if dual_edge and lane_offset is not None and abs(lane_offset) < 0.30 and abs(h) < 22.0:
        return base_steer

    mh, mw = da_mask.shape[:2]
    # Also stay hands-off on straight roads (|h|<20 & |b|<24) when BOTH left and right sides
    # beside the car are green asphalt (e.g. a sun-glare/shadow hole ahead on a wide road), so
    # we never swerve left into an oncoming lane just because it is greener than the glare patch.
    if abs(h) < 20.0 and abs(b) < 24.0:
        left_da = float(np.mean(da_mask[int(mh * 0.60):int(mh * 0.78), int(mw * 0.08):int(mw * 0.36)] > 0))
        right_da = float(np.mean(da_mask[int(mh * 0.60):int(mh * 0.80), int(mw * 0.64):int(mw * 0.92)] > 0))
        if min(left_da, right_da) >= 0.12:
            return base_steer
    free = (da_mask > 0).astype(np.uint8)
    free[int(mh * 0.78):, :int(mw * 0.23)] = 0  # exclude bottom-left minimap box
    if vehicle_boxes and frame_w > 0 and frame_h > 0:
        pad = max(2, int(mw * 0.025))
        for x1, y1, x2, y2 in vehicle_boxes:
            mx1 = max(0, int(x1 / frame_w * mw) - pad)
            mx2 = min(mw, int(x2 / frame_w * mw) + pad)
            my1 = max(0, int(y1 / frame_h * mh))
            my2 = min(mh, int(y2 / frame_h * mh))
            free[my1:my2, mx1:mx2] = 0

    base_score = score_ground_arc_on_mask(free, base_steer, bend_deg=bend_deg, chase_cam=chase_cam, vp=vp)
    if base_score >= 0.62:
        return base_steer

    # Evaluate candidate steers around base_steer (never flipping opposite a >=22 deg GPS turn).
    best_s, best_obj = base_steer, base_score
    gps_dir = 1.0 if h > 8.0 else (-1.0 if h < -8.0 else 0.0)
    for s in np.linspace(-0.78, 0.78, 25):
        sf = float(s)
        if abs(h) >= 22.0 and (sf * h) < -0.04:
            continue
        ms = score_ground_arc_on_mask(free, sf, bend_deg=bend_deg, chase_cam=chase_cam, vp=vp)
        dist_pen = 0.45 * abs(sf - base_steer)
        dir_bonus = 0.14 * max(0.0, (sf - base_steer) * gps_dir)
        obj = ms - dist_pen + dir_bonus
        if obj > best_obj and ms >= base_score + 0.18:
            best_obj, best_s = obj, sf

    # Cap single-step mask correction to +-0.32 from base_steer so transitions stay silky smooth.
    delta = float(np.clip(best_s - base_steer, -0.32, 0.32))
    return float(np.clip(base_steer + delta, -0.65, 0.65))


class RoadSegmenter:
    """Multi-task YOLOP FP16 road + lane segmenter with rate staggering and EMA path smoothing."""

    def __init__(self, imgsz=(256, 448), every_n=2, chase_cam=True):
        """Load pretrained YOLOP on CUDA FP16 and run one warm-up pass."""
        import torch

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device.type == "cuda"
        self.inp_h, self.inp_w = imgsz
        self.every_n = max(1, every_n)
        self.chase_cam = chase_cam
        self._tick = 0
        self._last_result: RoadResult | None = None
        self._offset_ema: float | None = None
        self._far_ema: float | None = None
        self._dual_edge: bool = False
        self._da_guard_ema: float = 0.0
        self._vp_ema: tuple[float, float] = (0.50, 0.45)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torch.meshgrid.*")
            self.model = torch.hub.load("hustvl/yolop", "yolop", pretrained=True, trust_repo=True)
        self.model = self.model.to(self.device).eval()
        if self.half:
            self.model = self.model.half()

        # Pre-allocate ImageNet normalization tensors on GPU so preprocessing stays fast.
        self._mean = torch.from_numpy(_MEAN).to(self.device)
        self._std = torch.from_numpy(_STD).to(self.device)
        if self.half:
            self._mean = self._mean.half()
            self._std = self._std.half()

        # Warm-up pass compiles CUDA kernels before the live 20 Hz loop begins.
        dummy = torch.zeros((1, 3, self.inp_h, self.inp_w), device=self.device,
                            dtype=torch.float16 if self.half else torch.float32)
        with torch.no_grad(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*torch.meshgrid.*")
            self.model(dummy)
        dev_name = torch.cuda.get_device_name(0) if self.half else "CPU"
        print(f"RoadSegmenter ready: YOLOP on {dev_name} ({'FP16' if self.half else 'FP32'}, "
              f"{self.inp_w}x{self.inp_h}, 1/{self.every_n} ticks)")

    def step(self, frame_rgb, heading_deg=0.0, bend_deg=0.0):
        """Run YOLOP every `every_n` ticks and fuse lane keeping + GPS route into one planned path."""
        frame_h, frame_w = frame_rgb.shape[:2]
        self._tick += 1
        run_net = self._last_result is None or (self._tick % self.every_n) == 1 or self.every_n == 1

        if run_net:
            t0 = time.perf_counter()
            resized = cv2.resize(frame_rgb, (self.inp_w, self.inp_h), interpolation=cv2.INTER_AREA)
            x = self.torch.from_numpy(resized).to(self.device, non_blocking=True)
            x = x.permute(2, 0, 1).to(self.torch.float16 if self.half else self.torch.float32)
            x = (x / 255.0 - self._mean) / self._std
            x = x.unsqueeze(0)

            with self.torch.no_grad(), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*torch.meshgrid.*")
                _, da_out, ll_out = self.model(x)

            da_mask = da_out.argmax(1)[0].cpu().numpy().astype(np.uint8)
            ll_mask = ll_out.argmax(1)[0].cpu().numpy().astype(np.uint8)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            lane_offset, lane_far, dual_edge, drivable_ratio, vp_raw = estimate_lane_geometry(
                da_mask, ll_mask, chase_cam=self.chase_cam
            )
            if vp_raw is not None:
                # Smoothly lock onto the live road horizon (auto-adapts to camera height & hills).
                vx_old, vy_old = self._vp_ema
                self._vp_ema = (vx_old * 0.85 + vp_raw[0] * 0.15, vy_old * 0.85 + vp_raw[1] * 0.15)
            else:
                # Relax vp_x gently back to center when lanes vanish, keeping learned camera height vp_y.
                vx_old, vy_old = self._vp_ema
                self._vp_ema = (vx_old * 0.92 + 0.50 * 0.08, vy_old)
            if lane_offset is not None and lane_far is not None:
                self._dual_edge = dual_edge
                self._offset_ema = lane_offset if self._offset_ema is None else (
                    self._offset_ema * 0.72 + lane_offset * 0.28
                )
                self._far_ema = lane_far if self._far_ema is None else (
                    self._far_ema * 0.72 + lane_far * 0.28
                )
            elif self._offset_ema is not None:
                # Decay gently back to 0 when lane lines temporarily disappear instead of snapping.
                self._dual_edge = False
                self._offset_ema *= 0.85
                if self._far_ema is not None:
                    self._far_ema *= 0.85
                if abs(self._offset_ema) < 0.02:
                    self._offset_ema = None
                    self._far_ema = None
            da_guard_raw = estimate_drivable_guardrail(
                da_mask, dual_edge=self._dual_edge, lane_offset=self._offset_ema
            )
            self._da_guard_ema = self._da_guard_ema * 0.50 + da_guard_raw * 0.50
            if abs(self._da_guard_ema) < 0.02:
                self._da_guard_ema = 0.0
        else:
            da_mask = self._last_result.drivable_mask
            ll_mask = self._last_result.lane_mask
            drivable_ratio = self._last_result.drivable_ratio
            infer_ms = self._last_result.infer_ms

        # Update the fused Lane+GPS+Drivable planned path at full 20 Hz even when YOLOP runs at 10 Hz.
        centerline, planned_steer = plan_fused_path(
            frame_w, frame_h,
            lane_offset=self._offset_ema,
            lane_far=self._far_ema,
            heading_deg=heading_deg,
            bend_deg=bend_deg,
            dual_edge=self._dual_edge,
            chase_cam=self.chase_cam,
            da_guard_steer=self._da_guard_ema,
        )

        self._last_result = RoadResult(
            drivable_mask=da_mask,
            lane_mask=ll_mask,
            centerline=centerline,
            lane_offset=self._offset_ema,
            planned_steer=planned_steer,
            drivable_ratio=drivable_ratio,
            infer_ms=infer_ms,
            dual_edge=self._dual_edge,
            vp=self._vp_ema,
        )
        return self._last_result
