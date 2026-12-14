"""
drive_test.py  (Phase 1: virtual controller, kill switch, latency, GPS tracking)

Creates a virtual Xbox 360 pad (ViGEmBus) that chiaki-ng forwards to the PS5.

Modes:
  python drive_test.py drive      scripted drive: forward, left, right, brake
  python drive_test.py throttle   one second of full throttle, then release
  python drive_test.py route      inspect the minimap without sending controller input
  python drive_test.py detect     manual preview with YOLO vehicle boxes, CIPO, and GPS
                                  (add --road for YOLOP drivable-area & lane segmentation)
  python drive_test.py follow     closed-loop GPS steering test (with DualSense override)
  python drive_test.py fsd        combined GPS + lane + CIPO controller (starts in Manual shadow
                                  mode; press F8 to engage, F7 or DualSense brake/steer to release)
  python drive_test.py latency    presses OPTIONS (pause menu) and times how long
                                  until the chiaki-ng window changes

Global hotkeys (work while chiaki-ng has focus):
  F8   engage (starts the test; auto-starts session recording when --record is active)
  F7   KILL: neutral + release the virtual pad immediately
  F9   manually start or stop full-session recording at any time
  F6   copy the current Drive debug image to the Windows clipboard
  F12  toggle GPS overlay (or quit when no overlay is active)

Safety: a watchdog thread releases the pad if no command arrives for
WATCHDOG_S while engaged (e.g. the main loop stalls or crashes).

Run latency mode on foot or parked, in a quiet spot, with the pause menu closed.
"""
import argparse
from collections import deque
import csv
import ctypes
from dataclasses import dataclass, field
from datetime import datetime
import io
import math
import os
import threading
import time

import cv2
import numpy as np
from capture import Grabber, client_region, find_window, key_down, pressed

# ---------------- configuration & shared safety state ----------------
ENGAGE_KEY, KILL_KEY, COPY_KEY, REC_KEY, QUIT_KEY = 0x77, 0x76, 0x75, 0x78, 0x7B  # F8, F7, F6, F9, F12
WATCHDOG_S = 0.3       # max silence allowed before auto-releasing the virtual pad
HZ = 20                # 20 Hz control loop -> 50 ms per tick
DIFF_THRESHOLD = 20    # mean abs gray diff (0-255) that counts as "screen changed"
DEBUG_TITLE = "Drive debug"
FOLLOW_SECONDS = 4.0
SNAP_ROOT = os.path.join("data", "snaps")
_debug_placed = False
_debug_opened = False
_copied_until = 0.0

# Scripted open-loop test sequence: (duration_s, steer -1..1, brake 0..1)
SCRIPT = [
    (2.0, 0.0, 0.0),
    (1.5, -0.5, 0.0),
    (1.5, 0.5, 0.0),
    (2.0, 0.0, 0.8),
]

# Shared state accessed by both the main loop and the background safety watcher thread.
pad = None
vg = None
lock = threading.Lock()
engaged = False
quit_flag = False
last_cmd = 0.0


# ---------------- virtual controller & safety layer ----------------
def send(steer=0.0, throttle=0.0, brake=0.0, cam_rx=0.0, options=False):
    """Send one control update to the virtual Xbox pad and refresh the watchdog timer.

    `cam_rx` optionally pans the right thumbstick horizontally (-1 left .. +1 right) for
    closed-loop chase-camera centering during sharp turns. Returns False if not engaged.
    """
    global last_cmd
    with lock:
        if not engaged:
            return False
        pad.left_joystick_float(steer, 0.0)
        pad.right_joystick_float(cam_rx, 0.0)
        pad.right_trigger_float(throttle)  # R2 = gas
        pad.left_trigger_float(brake)      # L2 = brake
        if options:
            pad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_START)
        else:
            pad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_START)
        pad.update()
        last_cmd = time.perf_counter()
        return True


def release(reason):
    """Immediately disengage and reset every virtual stick/trigger/button to neutral."""
    global engaged
    with lock:
        was_engaged = engaged
        engaged = False
        pad.reset()
        pad.update()
    if was_engaged:
        print(f"\n[RELEASED] {reason}")


def handle_hotkey(vk, overlay=None):
    """Process F7 (kill), F8 (engage), and F12 (toggle overlay or quit) safely."""
    global engaged, quit_flag, last_cmd
    if vk == KILL_KEY:
        release("kill switch (F7)")
    elif vk == QUIT_KEY:
        # In GPS modes with an active overlay, F12 toggles the marks; closing Drive debug exits.
        if overlay is not None:
            overlay.toggle()
            return
        release("quit (F12)")
        quit_flag = True
    elif vk == ENGAGE_KEY:
        with lock:
            if engaged or quit_flag:
                return
            engaged = True
            last_cmd = time.perf_counter()
        print("[ENGAGED]")


def watcher(overlay=None):
    """Background safety thread (200 Hz): polls global hotkeys and enforces the 300 ms watchdog.

    Runs independently of the main loop so F7 kill and watchdog timeout still work
    even if perception or OpenCV stalls.
    """
    while not quit_flag:
        for vk in (ENGAGE_KEY, KILL_KEY, QUIT_KEY):
            if pressed(vk):
                handle_hotkey(vk, overlay)
        if engaged and time.perf_counter() - last_cmd > WATCHDOG_S:
            release(f"watchdog: no command for {WATCHDOG_S * 1000:.0f} ms")
        time.sleep(0.005)


# ---------------- timing & math helpers ----------------
def small_gray(frame):
    """Downscale an RGB frame to 160x90 grayscale for fast pixel-difference latency checks."""
    return cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_RGB2GRAY)


def hold(seconds, **cmd):
    """Repeatedly send `cmd` at 20 Hz for `seconds` (keeps feeding the watchdog).

    Returns False immediately if disengaged mid-hold.
    """
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if not send(**cmd):
            return False
        time.sleep(1 / HZ)
    return True


def stats(name, xs):
    """Print median, min, 90th percentile, and max latency statistics in milliseconds."""
    if xs:
        a = np.array(xs)
        print(f"{name}: median {np.median(a):.1f} ms, min {a.min():.1f}, "
              f"p90 {np.percentile(a, 90):.1f}, max {a.max():.1f}  (n={len(a)})")


# ---------------- minimap GPS perception (classical CV) ----------------
def minimap_bounds(frame):
    """Return (left, top, right, bottom) pixel bounds of the bottom-left GTA minimap."""
    height, width = frame.shape[:2]
    return (round(0.015 * width), round(0.80 * height),
            round(0.195 * width), round(0.98 * height))


def minimap_crop(frame):
    """Slice out the minimap sub-image from a full captured game frame."""
    left, top, right, bottom = minimap_bounds(frame)
    return frame[top:bottom, left:right]


@dataclass
class RouteInfo:
    """Snapshot of what the GPS tracker sees on a single minimap frame."""
    player: tuple[int, int]                  # detected player-arrow center in minimap pixels
    target: tuple[int, int] | None = None    # near lookahead point along the route (for steering)
    far_target: tuple[int, int] | None = None  # far lookahead point (for upcoming bend detection)
    heading: float | None = None             # steering angle in degrees (- left, 0 straight, + right)
    bend: float = 0.0                        # angle difference between far and near lookahead
    route_len: float = 0.0                   # remaining route length normalized by minimap height
    pin_visible: bool = False                # True once the cyan waypoint pin drops inside the minimap
    state: str = "LOST"                      # TRACKING | TURN | ARRIVING | ARRIVED | UTURN | WAYPOINT | LOST
    car_yaw: float = 0.0                     # player arrow angle relative to camera-up (- left, 0 up, + right)
    gps_pts: list[tuple[float, float]] = field(default_factory=list)  # ordered (dx_h, dz_h) route points for 3D AR projection


def _band_point(ys, xs, dists, target_d, scale):
    """Pick the median (x, y) of route pixels near geodesic distance `target_d`, scaled back to full minimap."""
    band = np.abs(dists - target_d) <= 2.0
    if not np.any(band):
        # Fallback guarantees we never take the median of an empty slice.
        idx = int(np.argmin(np.abs(dists - target_d)))
        return round(float(xs[idx]) / scale), round(float(ys[idx]) / scale)
    return round(float(np.median(xs[band])) / scale), round(float(np.median(ys[band])) / scale)


def _route_bfs(mask, start_y, start_x):
    """Run an 8-connected breadth-first search along the cyan route mask from (start_y, start_x).

    Measuring geodesic distance *along the road* (instead of straight-line Euclidean distance)
    keeps the lookahead following 90-degree turns and hairpins without jumping across gaps.
    """
    h, w = mask.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    dist[start_y, start_x] = 0
    q = deque([(start_y, start_x)])
    while q:
        y, x = q.popleft()
        nd = dist[y, x] + 1
        y0, y1 = max(0, y - 1), min(h, y + 2)
        x0, x1 = max(0, x - 1), min(w, x + 2)
        for ny in range(y0, y1):
            for nx in range(x0, x1):
                if mask[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = nd
                    q.append((ny, nx))
    ys, xs = np.nonzero(dist >= 0)
    return ys, xs, dist[ys, xs].astype(np.float32)


def detect_player(minimap):
    """Locate the circular player-arrow badge in the lower-center minimap (both dark and white styles).

    GTA renders the player icon either as a black circle with a white arrow OR a white circle
    with a black arrow depending on state/vehicle. Checking both polarities inside the fixed
    lower-center slot prevents false 'Paused / Menu' dropouts while still hiding menus.
    """
    h, w = minimap.shape[:2]
    if h < 20 or w < 20:
        return None

    # The player arrow never moves out of this tight lower-center band on the minimap.
    y0, y1 = round(h * 0.68), round(h * 0.85)
    x0, x1 = round(w * 0.36), round(w * 0.58)
    roi = minimap[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    rh, rw = hsv.shape[:2]

    # Pure bright white pixels: high brightness (V > 175) and low color saturation (S < 60).
    white = ((hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 60)).astype(np.uint8)
    count, _, cc_stats, centroids = cv2.connectedComponentsWithStats(white)

    best = None
    max_circle_a = max(60, round(h * w * 0.025))
    for cid in range(1, count):
        area = cc_stats[cid, cv2.CC_STAT_AREA]
        if not (2 <= area <= max_circle_a):
            continue
        bx, by = cc_stats[cid, cv2.CC_STAT_LEFT], cc_stats[cid, cv2.CC_STAT_TOP]
        bw, bh = cc_stats[cid, cv2.CC_STAT_WIDTH], cc_stats[cid, cv2.CC_STAT_HEIGHT]
        cx_r, cy_r = int(round(centroids[cid][0])), int(round(centroids[cid][1]))

        # Polarity A: small white arrow surrounded by a dark circular badge.
        # Use grayscale brightness (NOT HSV saturation): S = (max-min)/max spikes to 150-230
        # on near-black pixels over blue water or tan roads, which caused false Paused dropouts.
        is_dark_badge = False
        if area <= max(35, round(h * w * 0.005)) and bw <= max(12, w * 0.08) and bh <= max(12, h * 0.12):
            r = max(4, round(min(h, w) * 0.045))
            ring_g = gray[max(0, cy_r - r):min(rh, cy_r + r + 1), max(0, cx_r - r):min(rw, cx_r + r + 1)]
            if float(np.mean(ring_g < 85)) >= 0.28 and int(ring_g.min()) < 50:
                is_dark_badge = True

        # Polarity B: round white circular badge enclosing a dark arrow in its center.
        is_white_badge = False
        if area >= max(14, round(h * w * 0.0015)) and 0.70 <= bw / max(1, bh) <= 1.45:
            patch_g = gray[by:by + bh, bx:bx + bw]
            if int(patch_g.min()) < 75 and float(np.mean(patch_g < 95)) >= 0.04:
                is_white_badge = True

        if not (is_dark_badge or is_white_badge):
            continue
        cx, cy = float(centroids[cid][0] + x0), float(centroids[cid][1] + y0)
        score = abs(cy - h * 0.76) + abs(cx - w * 0.46) * 0.5
        if best is None or score < best[0]:
            best = (score, (round(cx), round(cy)))
    return best[1] if best is not None else None


def _pin_inside_minimap(small):
    """Return True if the cyan waypoint pin's dark center hole is clearly inside the minimap interior.

    When the destination is far away, GTA pins the marker onto the minimap's outer border.
    Once the pin detaches from the border into the interior, we are ~1-2 seconds from arrival.
    """
    hs, ws = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    cyan = cv2.inRange(hsv, (78, 125, 135), (103, 255, 255))
    cnts, hier = cv2.findContours(cyan, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return False
    for i, c in enumerate(cnts):
        if hier[0][i][3] < 0:  # skip outer contours; we only want enclosed inner holes
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (2 <= bw <= max(10, ws // 10) and 2 <= bh <= max(10, hs // 8)):
            continue
        if not (0.55 <= bw / max(1, bh) <= 1.65):
            continue
        cx, cy = bx + bw // 2, by + bh // 2
        # Require the hole to be dark (black center dot) and detached from all four minimap borders.
        if int(gray[cy, cx]) > 75:
            continue
        if 0.25 * hs <= cy <= 0.82 * hs and 0.18 * ws <= cx <= 0.80 * ws:
            return True
    return False


def detect_waypoint_pin(small, scale):
    """Fallback detector for the cyan waypoint pin (cyan ring/teardrop with a black center dot).

    When no road route line is drawn (e.g. off-road or facing away from the destination),
    GTA still pins the cyan waypoint marker along the minimap edge. We check aspect ratio,
    topology (an enclosed hole), and center darkness so wide cyan car icons are ignored.
    """
    hs, ws = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    mask = cv2.inRange(hsv, (78, 125, 135), (103, 255, 255))
    # Ignore the very top banner strip above the minimap (where the cyan Turn Right icon appears).
    mask[:round(hs * 0.08)] = 0

    count, labels, cc_stats, centroids = cv2.connectedComponentsWithStats(mask)
    min_a = max(12, round(hs * ws * 0.0012))
    max_a = max(60, round(hs * ws * 0.04))
    best = None
    for cid in range(1, count):
        area = cc_stats[cid, cv2.CC_STAT_AREA]
        if not (min_a <= area <= max_a):
            continue
        bw, bh = cc_stats[cid, cv2.CC_STAT_WIDTH], cc_stats[cid, cv2.CC_STAT_HEIGHT]
        # Waypoint pins are round/teardrop (~0.7-1.1); personal-vehicle car icons are wide (~1.6+).
        if not (0.60 <= bw / max(1, bh) <= 1.25):
            continue
        bx, by = cc_stats[cid, cv2.CC_STAT_LEFT], cc_stats[cid, cv2.CC_STAT_TOP]
        # Require a dark pixel right at the center (the black dot inside the cyan ring).
        if int(gray[by + bh // 2, bx + bw // 2]) > 75:
            continue
        # Topology check: a waypoint pin is a closed cyan ring with >=1 enclosed inner contour hole.
        comp = (labels[by:by + bh, bx:bx + bw] == cid).astype(np.uint8)
        _, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None or int(np.sum(hier[0, :, 3] >= 0)) < 1:
            continue
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
        # Prefer the largest matching pin (cleanest match over tiny noise).
        if best is None or area > best[0]:
            best = (area, (round(cx / scale), round(cy / scale)))
    return best[1] if best is not None else None


def _build_arrow_templates(size=31, angles=range(-74, 75, 2)):
    """Pre-build normalized rotated chevron templates for GTA 6's minimap player icon.

    Restricted to [-74..+74 deg] because real chase-camera lag during driving never exceeds ~65 deg,
    which mathematically eliminates the +/-120 deg equilateral-triangle rotational symmetry trap.
    """
    c = size / 2.0
    gy, gx = np.mgrid[0:size, 0:size]
    rmask = ((gx - c) ** 2 + (gy - c) ** 2) <= (0.38 * size) ** 2
    base_pts = np.array([
        [0.0, -0.34],
        [0.24, 0.22],
        [0.0, 0.12],
        [-0.24, 0.22],
    ], dtype=np.float32) * size

    tpls = []
    for deg in angles:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
        pts = (base_pts @ rot.T) + np.array([c, c], dtype=np.float32)
        t = np.zeros((size, size), dtype=np.float32)
        t[rmask] = -1.0
        cv2.fillPoly(t, [np.round(pts).astype(np.int32)], 1.0)
        v = t[rmask]
        v = v - v.mean()
        v /= (np.linalg.norm(v) + 1e-6)
        tpls.append((float(deg), v))
    return tpls, rmask


_ARROW_TEMPLATES, _ARROW_RMASK = _build_arrow_templates(31)


def estimate_player_yaw(minimap, player):
    """Measure the car's true minimap arrow yaw (-180..+180 deg, 0=camera-up, -left, +right).

    GTA 6's minimap rotates with the chase camera rather than the car chassis, so during sharp
    turns the camera lags up to ~60 deg behind the car while the white player arrow rotates to
    show the car's true nose angle. Sub-pixel aligning the circular badge and correlating against
    rotated chevron templates recovers car_yaw to ~2-4 deg in <0.15 ms CPU.
    """
    h, w = minimap.shape[:2]
    if h < 40 or w < 60 or player is None:
        return None, 0.0
    px, py = round(player[0]), round(player[1])
    pr = max(8, round(h * 0.08))
    x0, y0 = max(0, px - pr), max(0, py - pr)
    x1, y1 = min(w, px + pr + 1), min(h, py + pr + 1)
    patch = minimap[y0:y1, x0:x1]
    if patch.size == 0 or patch.shape[0] < 9 or patch.shape[1] < 9:
        return None, 0.0

    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ph, pw = gray.shape[:2]
    yy, xx = np.mgrid[0:ph, 0:pw]
    r0 = np.hypot(xx - (px - x0), yy - (py - y0))

    # Auto-detect badge polarity (white arrow inside dark circle vs black arrow inside white circle).
    dark_m = (gray < 100) & (r0 <= pr * 0.85)
    bright_m = (gray > 185) & (r0 <= pr * 0.85)
    if int(np.sum(dark_m)) >= int(np.sum(bright_m)):
        pol = 1.0
        foot = cv2.morphologyEx(dark_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    else:
        pol = -1.0
        foot = cv2.morphologyEx(bright_m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    ys, xs = np.nonzero(foot)
    if len(xs) < 12:
        return None, 0.0
    cx_sub, cy_sub = float(np.mean(xs)), float(np.mean(ys))
    rad_est = float(np.clip(np.sqrt(len(xs) / math.pi), 4.0, pr * 0.9))

    size = 31
    scale = size / (2.2 * rad_est)
    mat = np.array([[scale, 0.0, size / 2.0 - cx_sub * scale],
                    [0.0, scale, size / 2.0 - cy_sub * scale]], dtype=np.float32)
    p31 = cv2.warpAffine(gray, mat, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    pv = p31[_ARROW_RMASK] * pol
    pv = pv - pv.mean()
    pn = float(np.linalg.norm(pv))
    if pn < 10.0:
        return None, 0.0
    pu = pv / pn

    best_sc, best_deg = -1.0, 0.0
    for deg, tv in _ARROW_TEMPLATES:
        sc = float(np.dot(pu, tv))
        if sc > best_sc:
            best_sc, best_deg = sc, deg
    return best_deg, best_sc


def _apply_car_yaw_damping(raw_heading, car_yaw):
    """Subtract camera-lag `car_yaw` ONLY as a one-way anti-oversteer guard.

    When the car's nose turns ahead of GTA's chase camera (e.g. raw GPS = -58 deg, white arrow
    car_yaw = -55 deg), both have the same sign, so subtracting `car_yaw` reduces heading error
    straight down to ~-3 deg so the car stops turning and lets the game's camera auto-adjust.
    Never flips sign or adds extra steering error (making straight-road oscillation impossible).
    """
    if (raw_heading * car_yaw) > 0.0:
        if raw_heading > 0.0:
            return max(0.0, raw_heading - car_yaw)
        return min(0.0, raw_heading - car_yaw)
    return raw_heading


def route_target(minimap, player=None, car_yaw=0.0):
    """Extract near/far GPS lookahead targets, car-relative heading, and bend curvature from one minimap."""
    height, width = minimap.shape[:2]
    if player is None:
        player = detect_player(minimap) or (round(width * 0.48), round(height * 0.76))
    if height < 10 or width < 10:
        return RouteInfo(player=player, car_yaw=car_yaw)

    # Downscale large minimap crops (e.g. 1440p) to <=160 px wide so BFS stays under ~2 ms.
    scale = min(1.0, 160.0 / width)
    if scale < 1.0:
        small = cv2.resize(minimap, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = minimap

    # 1. Segment cyan GPS pixels in HSV color space and mask out top turn-banner / bottom border.
    hs, ws = small.shape[:2]
    px, py = player[0] * scale, player[1] * scale
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (78, 95, 125), (103, 255, 255))
    mask[:round(hs * 0.18)] = 0
    mask[round(hs * 0.94):] = 0

    # Morphological close bridges tiny gaps caused by map blips or icons sitting on the route.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 2. Group cyan pixels into connected blobs and pick the true route component near the player.
    # Prefer large connected route strokes over tiny teal map icons (e.g. shops/garages on the
    # bottom border) that can sit slightly closer to the player arrow than the faded route start.
    count, labels, cc_stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = max(8, round(hs * ws * 0.0015))
    max_attach_sq = (hs * 0.42) ** 2
    candidates = []
    for cid in range(1, count):
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cys, cxs = np.nonzero(labels == cid)
        d2 = (cxs - px) ** 2 + (cys - py) ** 2
        idx = int(np.argmin(d2))
        md2 = float(d2[idx])
        if md2 <= max_attach_sq:
            candidates.append((area, md2, cid, int(cys[idx]), int(cxs[idx])))

    best = None
    if candidates:
        max_area = max(c[0] for c in candidates)
        # Drop tiny teal map icons (<30% of the main route blob's area) when a real route is visible.
        major = [c for c in candidates if c[0] >= max(min_area, int(max_area * 0.30))]
        chosen = min(major, key=lambda c: c[1])  # closest major route component to player
        best = (chosen[1], chosen[2], chosen[3], chosen[4])

    if best is None:
        # No cyan road line found: fall back to the cyan waypoint pin on the minimap edge.
        pin = detect_waypoint_pin(small, scale)
        if pin is None:
            return RouteInfo(player=player)
        raw_heading = math.degrees(math.atan2(pin[0] - player[0], player[1] - pin[1]))
        heading = _apply_car_yaw_damping(raw_heading, car_yaw)
        pin_dist = math.hypot(pin[0] - player[0], pin[1] - player[1]) / max(1, height)
        state = "UTURN" if abs(heading) > 105.0 else "WAYPOINT"
        return RouteInfo(
            player=player,
            target=pin,
            heading=heading,
            route_len=pin_dist,
            state=state,
            car_yaw=car_yaw,
        )

    # 3. Walk outward along the chosen route component with BFS to measure true path distance.
    _, cid, sy, sx = best
    comp_mask = labels == cid
    ys, xs, dists = _route_bfs(comp_mask, sy, sx)
    if len(dists) == 0:
        return RouteInfo(player=player, car_yaw=car_yaw)

    # 4. Compute Pure-Pursuit near lookahead (steering) and far lookahead (upcoming bend).
    # Subtract the fade-in gap near the player arrow so the near target stays close to the car
    # and follows curves instead of cutting across the inside grass/corner.
    max_dist = float(dists.max())
    start_gap = math.hypot(sx - px, sy - py)
    route_len = (max_dist + start_gap) / hs
    near_d = min(max_dist, max(hs * 0.05, hs * 0.24 - start_gap))
    target = _band_point(ys, xs, dists, near_d, scale)
    raw_heading = math.degrees(math.atan2(target[0] - player[0], player[1] - target[1]))
    # One-way camera-lag anti-oversteer: unwinds steering as soon as the car arrow aligns with GPS.
    heading = _apply_car_yaw_damping(raw_heading, car_yaw)

    far_target = None
    bend = 0.0
    if max_dist >= near_d + hs * 0.10:
        far_d = min(max_dist, max(near_d + hs * 0.16, hs * 0.46 - start_gap))
        far_target = _band_point(ys, xs, dists, far_d, scale)
        far_heading = math.degrees(math.atan2(far_target[0] - player[0], player[1] - far_target[1]))
        bend = (far_heading - raw_heading + 180.0) % 360.0 - 180.0

    # 5. Sample an ordered multi-point polyline along the cyan route (in minimap-height units
    # relative to the player arrow) so we can project real S-curves and upcoming turns onto the road!
    gps_pts = []
    max_proj = min(max_dist, hs * 0.64)
    if max_proj >= hs * 0.08:
        raw_pts = []
        n_samp = 14
        for k in range(n_samp + 1):
            d_k = max_proj * (k / n_samp)
            pt_k = _band_point(ys, xs, dists, d_k, scale)
            dx_h = (pt_k[0] - player[0]) / max(1, height)
            dz_h = (player[1] - pt_k[1]) / max(1, height)
            if dz_h > 0.01:
                raw_pts.append((dx_h, dz_h))
        if raw_pts:
            gps_pts = [(0.0, 0.0)] + raw_pts
            # Light spatial smoothing keeps the projected 3D AR ribbon silky around pixel steps.
            for _ in range(3):
                if len(gps_pts) >= 4:
                    sm = [gps_pts[0]]
                    for j in range(1, len(gps_pts) - 1):
                        sm.append((0.25 * gps_pts[j - 1][0] + 0.50 * gps_pts[j][0] + 0.25 * gps_pts[j + 1][0],
                                   0.25 * gps_pts[j - 1][1] + 0.50 * gps_pts[j][1] + 0.25 * gps_pts[j + 1][1]))
                    sm.append(gps_pts[-1])
                    gps_pts = sm

    pin_visible = _pin_inside_minimap(small)
    if abs(heading) > 105.0:
        state = "UTURN"
    elif pin_visible:
        state = "ARRIVING"
    elif abs(heading) > 22.0 or abs(bend) > 25.0:
        state = "TURN"
    else:
        state = "TRACKING"
    return RouteInfo(
        player=player,
        target=target,
        far_target=far_target,
        heading=heading,
        bend=bend,
        route_len=route_len,
        pin_visible=pin_visible,
        state=state,
        car_yaw=car_yaw,
        gps_pts=gps_pts,
    )


class RouteTracker:
    """Stateful GPS route tracker that smooths flickers, car arrow yaw, and waypoint arrival."""

    def __init__(self, grace_frames=10):
        """Initialize temporal tracking state (`grace_frames` tolerates brief minimap dropouts)."""
        self.grace_frames = grace_frames
        self.had_long_route = False
        self.seen_pin_inside = False
        self.min_len_seen = float("inf")
        self.lost_frames = 0
        self.last_info = None
        self._player_ema = None
        self._player_shape = None
        self._player_misses = 999  # frames since minimap player arrow was last seen
        self._yaw_ema = 0.0        # smoothed car-arrow yaw relative to camera-up (degrees)

    @property
    def in_gameplay(self):
        """True while the minimap player arrow is present (False in pause menu, map, or cinematics)."""
        return self._player_misses <= 12

    def reset(self):
        """Clear all route history and cached player-arrow coordinates."""
        self.had_long_route = False
        self.seen_pin_inside = False
        self.min_len_seen = float("inf")
        self.lost_frames = 0
        self.last_info = None
        self._player_ema = None
        self._player_shape = None
        self._player_misses = 999
        self._yaw_ema = 0.0

    def _track_player(self, minimap):
        """Smooth the detected player-arrow position with an exponential moving average (EMA)."""
        shape = minimap.shape[:2]
        if shape != self._player_shape:
            self._player_shape = shape
            self._player_ema = None
            self._player_misses = 999
        detected = detect_player(minimap)
        if detected is not None:
            self._player_misses = 0
            if self._player_ema is None:
                self._player_ema = (float(detected[0]), float(detected[1]))
            else:
                ax, ay = self._player_ema
                self._player_ema = (ax * 0.8 + detected[0] * 0.2, ay * 0.8 + detected[1] * 0.2)
        else:
            self._player_misses += 1
        if self._player_ema is not None:
            return (round(self._player_ema[0]), round(self._player_ema[1]))
        return None

    def _track_yaw(self, minimap, player):
        """Update slew-limited EMA of the player arrow yaw relative to camera-up (0 deg on straights)."""
        yaw_raw, score = estimate_player_yaw(minimap, player)
        if yaw_raw is not None and score >= 0.72:
            # Clamp tiny quantization around straight-ahead (|yaw| <= 5 deg) to prevent idle drift.
            if abs(yaw_raw) <= 5.0 and abs(self._yaw_ema) <= 6.0:
                yaw_raw = 0.0
            # Slew-limit per tick (<= 15 deg) so a 1-frame icon/shadow glitch can never jump wildly.
            step = float(np.clip((yaw_raw - self._yaw_ema) * 0.45, -15.0, 15.0))
            self._yaw_ema = float(np.clip(self._yaw_ema + step, -74.0, 74.0))
        else:
            # Gently decay back toward 0 deg if arrow is occluded or low-contrast.
            self._yaw_ema *= 0.88
        return self._yaw_ema

    def update(self, minimap):
        """Run single-frame GPS perception and update temporal ARRIVING/ARRIVED/LOST state."""
        player = self._track_player(minimap)
        car_yaw = self._track_yaw(minimap, player) if player is not None else 0.0
        info = route_target(minimap, player=player, car_yaw=car_yaw)
        if info.target is not None:
            self.lost_frames = 0
            # Remember once we've seen a full route and whether the waypoint pin actually entered
            # the minimap interior (prevents false ARRIVED when an overpass shadow splits the line).
            if info.route_len >= 0.48 and not info.pin_visible:
                self.had_long_route = True
                self.seen_pin_inside = False
                self.min_len_seen = info.route_len
            elif info.pin_visible:
                self.had_long_route = True
                self.seen_pin_inside = True
                self.min_len_seen = min(self.min_len_seen, 0.35)
            elif self.had_long_route:
                self.min_len_seen = min(self.min_len_seen, info.route_len)

            # Only transition to ARRIVING/ARRIVED once the destination pin has actually entered
            # the minimap interior (~1-2 s away), never from a shadowed mid-route gap.
            if self.had_long_route and self.seen_pin_inside and info.state not in ("UTURN", "WAYPOINT"):
                if info.route_len < 0.24:
                    info.state = "ARRIVED"
                elif info.pin_visible or info.route_len < 0.42:
                    info.state = "ARRIVING"
            self.last_info = info
            return info

        # Route disappeared: only treat as ARRIVED if the waypoint pin had already entered the minimap.
        self.lost_frames += 1
        if self.had_long_route and self.seen_pin_inside and self.min_len_seen < 0.42:
            info.state = "ARRIVED"
            return info
        # Otherwise, hold the last good estimate for a few grace frames before declaring LOST.
        if self.last_info is not None and self.lost_frames <= self.grace_frames:
            return self.last_info
        self.had_long_route = False
        self.seen_pin_inside = False
        self.min_len_seen = float("inf")
        info.state = "LOST"
        return info


# ---------------- live debug window & overlay bridge ----------------
def _draw_ground_ribbon_preview(preview, steer=None, bend_deg=0.0, vp=None,
                                cue="CLEAR", state="CRUISE", chase_cam=True):
    """Draw a camera-locked 3D ground-projected path ribbon flat onto the asphalt surface.

    Anchored to the live YOLOP horizon vanishing point `vp=(vp_x_norm, vp_y_norm)` and driven by
    the empirically calibrated steering arc so it auto-adapts to camera height (`High`/`Medium`)
    and hills without ever projecting raw minimap lines through buildings.
    """
    from road import project_ground_ribbon

    ph, pw = preview.shape[:2]
    if steer is None:
        return
    poly, center, left, right = project_ground_ribbon(
        pw, ph, steer, bend_deg=bend_deg, chase_cam=chase_cam, vp=vp
    )
    if len(center) < 2:
        return
    if state in ("NUDGE_L", "NUDGE_R"):
        fill_col, edge_col = (255, 220, 120), (255, 240, 170)
    elif cue == "BRAKE":
        fill_col, edge_col = (60, 65, 245), (100, 120, 255)
    elif cue == "CAUTION":
        fill_col, edge_col = (40, 175, 255), (100, 215, 255)
    else:
        fill_col, edge_col = (255, 190, 30), (255, 242, 120)  # glowing Tesla cyan-blue (BGR)

    # Render carpet fill and glowing rails onto separate layers so edges stay crisp on asphalt.
    fill_layer = preview.copy()
    cv2.fillPoly(fill_layer, [np.array(poly, dtype=np.int32)], fill_col, cv2.LINE_AA)
    edge_layer = fill_layer.copy()
    cv2.polylines(edge_layer, [np.array(left, dtype=np.int32)], False, edge_col, 2, cv2.LINE_AA)
    cv2.polylines(edge_layer, [np.array(right, dtype=np.int32)], False, edge_col, 2, cv2.LINE_AA)
    cv2.polylines(edge_layer, [np.array(center, dtype=np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)

    # Soft ego-car body cutout (lower center) so the path lies flat on the road ahead of the bumper.
    ego_fade = np.ones((ph, pw), dtype=np.float32)
    if chase_cam:
        ego_mask = np.zeros((ph, pw), dtype=np.uint8)
        cv2.ellipse(ego_mask, (int(pw * 0.50), int(ph * 0.75)),
                    (int(pw * 0.105), int(ph * 0.105)), 0, 0, 360, 255, -1)
        ego_fade -= cv2.GaussianBlur(ego_mask.astype(np.float32) / 255.0, (13, 13), 0) * 0.90

    # Blend fill softly (0.42) and rails brightly (0.82) wherever drawn pixels differ from base.
    changed_edge = np.any(edge_layer != fill_layer, axis=2)
    alpha = np.where(changed_edge, 0.85, 0.42).astype(np.float32) * ego_fade
    changed_any = np.any(edge_layer != preview, axis=2)
    alpha = np.where(changed_any, alpha, 0.0)[:, :, None]
    preview[:] = (edge_layer.astype(np.float32) * alpha
                  + preview.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def _draw_road_preview(preview, road, frame_w, frame_h, cue="CLEAR"):
    """Overlay YOLOP drivable asphalt (green) and lane markings (orange) on the preview."""
    ph, pw = preview.shape[:2]
    da = cv2.resize(road.drivable_mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
    ll = cv2.resize(road.lane_mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
    # Blend drivable asphalt lightly in green and paint lane markings bright orange.
    mask_da = da > 0
    preview[mask_da] = (preview[mask_da].astype(np.float32) * 0.72
                        + np.array([40, 210, 80], dtype=np.float32) * 0.28).astype(np.uint8)
    preview[ll > 0] = (0, 140, 255)


def _draw_perception_preview(preview, perception, frame_w, frame_h):
    """Draw scaled vehicle boxes, CIPO highlight, and forward corridor onto the Drive debug image."""
    ph, pw = preview.shape[:2]
    sx, sy = pw / max(1, frame_w), ph / max(1, frame_h)
    corridor_color = {"CLEAR": (255, 215, 68), "CAUTION": (48, 184, 255), "BRAKE": (59, 59, 255)}.get(
        perception.cue, (255, 215, 68)
    )
    pts = np.array([(round(x * sx), round(y * sy)) for x, y in perception.corridor], dtype=np.int32)
    cv2.polylines(preview, [pts], True, corridor_color, 1, cv2.LINE_AA)
    for obj in perception.objects:
        x1, y1, x2, y2 = obj.box
        p1, p2 = (round(x1 * sx), round(y1 * sy)), (round(x2 * sx), round(y2 * sy))
        if obj.is_cipo:
            color = (59, 59, 255) if perception.cue == "BRAKE" else (48, 184, 255)
            thick = 2
        else:
            color = (136, 240, 69) if obj.cls_name != "person" else (204, 102, 255)
            thick = 1
        cv2.rectangle(preview, p1, p2, color, thick)


def copy_bgr_to_clipboard(bgr_image):
    """Copy a BGR OpenCV image directly to the Windows clipboard as CF_DIB (paste with Ctrl+V)."""
    from PIL import Image

    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).convert("RGB").save(buf, "BMP")
    dib = buf.getvalue()[14:]  # strip the 14-byte BMP file header to get a raw CF_DIB payload

    kernel32 = ctypes.windll.kernel32
    user32 = ctypes.windll.user32
    kernel32.GlobalAlloc.argtypes = (ctypes.c_uint, ctypes.c_size_t)
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = (ctypes.c_void_p,)
    user32.SetClipboardData.argtypes = (ctypes.c_uint, ctypes.c_void_p)
    user32.SetClipboardData.restype = ctypes.c_void_p

    # GMEM_MOVEABLE (0x0002) is required by SetClipboardData; Windows takes ownership on success.
    hmem = kernel32.GlobalAlloc(0x0002, len(dib))
    if not hmem:
        return False
    ptr = kernel32.GlobalLock(hmem)
    ctypes.memmove(ptr, dib, len(dib))
    kernel32.GlobalUnlock(hmem)

    if not user32.OpenClipboard(0):
        return False
    try:
        user32.EmptyClipboard()
        user32.SetClipboardData(8, hmem)  # 8 = CF_DIB
        return True
    finally:
        user32.CloseClipboard()


def _place_debug_beside(frame_region, canvas_w, canvas_h):
    """Place Drive debug next to chiaki-ng once without moving or resizing chiaki-ng."""
    global _debug_placed
    if _debug_placed or frame_region is None:
        return
    left, top, right, bottom = frame_region
    # Place to the right of chiaki-ng if there is room on that monitor; otherwise place below.
    cv2.moveWindow(DEBUG_TITLE, right + 8, max(0, top))
    _debug_placed = True


class CueSnapper:
    """Auto-saves Drive debug PNGs + CSV metrics for calibration or detection-accuracy audits.

    - mode='cue': saves on CAUTION / BRAKE transitions (and sustained BRAKE every cooldown_s).
    - mode='green': saves whenever any green (non-CIPO) object is detected (throttled by cooldown_s)
      so we can audit detection precision (false boxes) and recall (missed vehicles).
    """

    def __init__(self, out_dir=None, cooldown_s=1.2, mode="cue"):
        """Prepare dated output directory (data/snaps/YYYY-MM-DD_<mode>/), snap mode, and CSV log."""
        if out_dir is None:
            out_dir = os.path.join(SNAP_ROOT, f"{datetime.now().strftime('%Y-%m-%d')}_{mode}")
        self.out_dir = out_dir
        self.cooldown_s = cooldown_s
        self.mode = mode
        self._last_cue = "CLEAR"
        self._last_save_t = 0.0
        self.saved_count = 0

    def maybe_save(self, canvas, perception):
        """Save a snapshot + CSV row when the configured trigger condition fires."""
        if perception is None:
            self._last_cue = "CLEAR"
            return None

        now = time.perf_counter()
        if self.mode == "green":
            greens = [o for o in perception.objects if not o.is_cipo]
            if not greens or (now - self._last_save_t) < self.cooldown_s:
                return None
            os.makedirs(self.out_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            fname = f"{stamp}_GREEN_n{len(greens)}_spd{round(perception.speed):02d}.png"
            fpath = os.path.join(self.out_dir, fname)
            cv2.imwrite(fpath, canvas)
            csv_path = os.path.join(self.out_dir, "events.csv")
            write_header = not os.path.exists(csv_path)
            summary = ";".join(f"#{o.track_id}:{o.cls_name}:{o.conf:.2f}" for o in greens)
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["timestamp", "file", "green_count", "total_count", "speed", "objects"])
                w.writerow([stamp, fname, len(greens), len(perception.objects),
                            f"{perception.speed:.1f}", summary])
            self._last_save_t = now
            self.saved_count += 1
            print(f"[GREEN SNAP #{self.saved_count}] {fname} ({summary})")
            return fpath

        if perception.cipo is None:
            self._last_cue = "CLEAR"
            return None
        cue = perception.cue
        entered = cue in ("CAUTION", "BRAKE") and cue != self._last_cue
        sustained_brake = cue == "BRAKE" and (now - self._last_save_t) >= self.cooldown_s
        self._last_cue = cue
        if not (entered or sustained_brake):
            return None
        # Allow immediate capture when escalating CAUTION -> BRAKE; throttle repeats.
        if not entered and (now - self._last_save_t) < self.cooldown_s:
            return None

        os.makedirs(self.out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = f"{stamp}_{cue}_spd{round(perception.speed):02d}.png"
        fpath = os.path.join(self.out_dir, fname)
        cv2.imwrite(fpath, canvas)

        csv_path = os.path.join(self.out_dir, "events.csv")
        write_header = not os.path.exists(csv_path)
        cipo = perception.cipo
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(["timestamp", "file", "cue", "speed", "prox_y", "width",
                            "ttc_s", "brake_lights", "lead_id"])
            w.writerow([
                stamp,
                fname,
                cue,
                f"{perception.speed:.1f}",
                f"{perception.cipo_prox_y:.3f}",
                f"{perception.cipo_width:.3f}",
                "" if (cipo is None or cipo.ttc_s is None) else f"{cipo.ttc_s:.2f}",
                int(cipo.brake_lights) if cipo is not None else 0,
                cipo.track_id if cipo is not None else "",
            ])
        self._last_save_t = now
        self.saved_count += 1
        print(f"[SNAP #{self.saved_count}] {fname} (y={perception.cipo_prox_y:.2f} w={perception.cipo_width:.2f})")
        return fpath


def show_debug(frame, capture_ms=None, loop_ms=None, route=False, follow=False,
               overlay=None, frame_region=None, route_info=None, tracker=None,
               perception=None, road=None, snapper=None, shadow=None, human_ctrl=None,
               ai_steer=None, drive_cmd=None, recorder=None):
    """Render the Drive debug preview window, update the in-game overlay, and pump OpenCV keys."""
    global _copied_until, _debug_opened
    # If the user clicked X while pygame/Tkinter pumped Win32 messages earlier in this tick,
    # do NOT call cv2.imshow() again (which would silently recreate the closed window!).
    if _debug_opened and not debug_visible():
        return -1
    prev_w = 400
    if frame is None:
        preview = np.zeros((225, prev_w, 3), dtype=np.uint8)
    else:
        height, width = frame.shape[:2]
        preview = cv2.resize(frame, (prev_w, max(1, round(height * prev_w / width))),
                             interpolation=cv2.INTER_AREA)
        preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
        if road is not None:
            _draw_road_preview(preview, road, width, height,
                               cue=perception.cue if perception is not None else "CLEAR")
        # Project the camera-locked 3D ground ribbon anchored to live road horizon `road.vp`.
        ribbon_steer = None
        if drive_cmd is not None and drive_cmd.state != "HOLD":
            ribbon_steer = drive_cmd.steer
        elif road is not None:
            ribbon_steer = road.planned_steer
        if ribbon_steer is not None:
            _draw_ground_ribbon_preview(
                preview,
                steer=ribbon_steer,
                bend_deg=route_info.bend if route_info is not None else 0.0,
                vp=road.vp if road is not None else None,
                cue=perception.cue if perception is not None else "CLEAR",
                state=drive_cmd.state if drive_cmd is not None else "CRUISE",
            )
        if perception is not None:
            _draw_perception_preview(preview, perception, width, height)

    mode = "ENGAGED" if engaged else "MANUAL"
    overlay_player, overlay_target = None, None
    hud_text = None
    gps_detail = ""
    if capture_ms is None:
        detail = "Waiting for F8" if frame is not None else "Waiting for capture"
    else:
        detail = f"Capture {capture_ms:.1f} ms  |  PC loop {loop_ms:.1f} ms"

    # In GPS modes, place the zoomed minimap in a compact right sidebar so it fits beside chiaki-ng.
    inset = None
    if route:
        gps_detail = "Waiting for capture"
        if frame is not None:
            minimap = minimap_crop(frame)
            if route_info is None:
                route_info = tracker.update(minimap) if tracker is not None else route_target(minimap)
            in_game = tracker.in_gameplay if tracker is not None else (route_info.target is not None)
            marked = minimap.copy()
            if not in_game:
                gps_detail = "Paused / Menu"
            elif route_info.state == "ARRIVED":
                gps_detail = "GPS ARRIVED"
            elif route_info.target is None:
                gps_detail = "No GPS route"
            else:
                bend_txt = f" b{route_info.bend:+.0f}" if abs(route_info.bend) >= 12 else ""
                gps_detail = f"{route_info.state} {route_info.heading:+.0f}d{bend_txt}"
                if follow and not engaged:
                    detail = f"{route_info.state} {route_info.heading:+.0f} deg  |  F8 to start"
                # Start the yellow GPS line outside the player badge (~9 px) so it never paints
                # over the white player arrow in live preview or recorded session.mp4 videos.
                px, py = route_info.player
                tx, ty = route_info.target
                dist_pt = math.hypot(tx - px, ty - py)
                if dist_pt > 10.0:
                    sx_l = round(px + (tx - px) * (9.0 / dist_pt))
                    sy_l = round(py + (ty - py) * (9.0 / dist_pt))
                    cv2.line(marked, (sx_l, sy_l), route_info.target, (255, 210, 60), 2, cv2.LINE_AA)
                cv2.circle(marked, route_info.target, 5, (255, 210, 60), -1, cv2.LINE_AA)
                # Draw a crisp green car-nose tick when chase-camera lag rotates the player arrow.
                if abs(route_info.car_yaw) >= 8.0:
                    rad_y = math.radians(route_info.car_yaw)
                    p_a = (round(px + 9.0 * math.sin(rad_y)), round(py - 9.0 * math.cos(rad_y)))
                    p_b = (round(px + 22.0 * math.sin(rad_y)), round(py - 22.0 * math.cos(rad_y)))
                    cv2.line(marked, p_a, p_b, (80, 255, 110), 2, cv2.LINE_AA)
                if route_info.far_target is not None:
                    cv2.line(marked, route_info.target, route_info.far_target, (80, 220, 255), 1, cv2.LINE_AA)
                    cv2.circle(marked, route_info.far_target, 3, (80, 220, 255), -1, cv2.LINE_AA)
                # Convert minimap-local coordinates into full game-window coordinates for GpsOverlay.
                left, top, _, _ = minimap_bounds(frame)
                overlay_player = (left + route_info.player[0], top + route_info.player[1])
                overlay_target = (left + route_info.target[0], top + route_info.target[1])
            inset = cv2.cvtColor(cv2.resize(marked, (184, 104), interpolation=cv2.INTER_LINEAR),
                                 cv2.COLOR_RGB2BGR)
        if perception is None and not (follow and not engaged):
            detail = gps_detail

    if perception is not None:
        cipo = perception.cipo
        lead_txt = ""
        if cipo is not None:
            ttc = f" {cipo.ttc_s:.1f}s" if cipo.ttc_s is not None else ""
            brk = " BRK" if cipo.brake_lights else ""
            lead_txt = f" | #{cipo.track_id} y={perception.cipo_prox_y:.2f} w={perception.cipo_width:.2f}{ttc}{brk}"
        if drive_cmd is not None:
            hud_text = (f"{mode} | {drive_cmd.state} | {perception.cue} | "
                        f"SPD {perception.speed:.0f}/{drive_cmd.target_speed:.0f} | "
                        f"S{drive_cmd.steer:+.2f} T{drive_cmd.throttle:.2f} B{drive_cmd.brake:.2f}")
            detail = (f"{drive_cmd.state} ({drive_cmd.reason}) | SPD {perception.speed:3.0f}/"
                      f"{drive_cmd.target_speed:.0f}{lead_txt}")
        else:
            hud_text = f"{mode} | {perception.cue} | SPD {perception.speed:.0f} | YOLO {perception.infer_ms:.0f}ms{lead_txt}"
            detail = f"{perception.cue} | SPD {perception.speed:4.0f} | {perception.infer_ms:.0f}ms{lead_txt}"
    elif drive_cmd is not None:
        hud_text = f"{mode} | {drive_cmd.state} ({drive_cmd.reason})"
        detail = f"{drive_cmd.state} ({drive_cmd.reason})"

    # Assemble the compact canvas (600 px wide with sidebar, fitting cleanly beside 720p chiaki-ng).
    banner_h = 50
    side_w = 200 if route else 0
    min_side_h = 242 if (route and drive_cmd is not None) else (200 if route else 0)
    body_h = max(preview.shape[0], min_side_h)
    canvas = np.full((banner_h + body_h, preview.shape[1] + side_w, 3), 20, dtype=np.uint8)
    canvas[banner_h:banner_h + preview.shape[0], :preview.shape[1]] = preview

    if route and inset is not None:
        sx = preview.shape[1] + 8
        sy = banner_h + 8
        canvas[sy:sy + 104, sx:sx + 184] = inset
        cv2.putText(canvas, gps_detail, (sx, sy + 124), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (230, 230, 230), 1, cv2.LINE_AA)
        if route_info is not None and route_info.target is not None:
            yaw_txt = f"  cam{route_info.car_yaw:+.0f}d" if abs(route_info.car_yaw) >= 6.0 else ""
            cv2.putText(canvas, f"len {route_info.route_len:.2f}{yaw_txt}", (sx, sy + 144),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
        if perception is not None:
            cv2.putText(canvas, f"{perception.speed:4.0f} km/h (VO)", (sx, sy + 166),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 235, 150), 1, cv2.LINE_AA)
        if road is not None:
            edge_tag = "2L" if road.dual_edge else "1L"
            off_txt = f"lane {road.lane_offset:+.2f} {edge_tag}" if road.lane_offset is not None else "lane --"
            cv2.putText(canvas, f"{off_txt} | {road.infer_ms:.0f}ms", (sx, sy + 186),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.39, (80, 220, 255), 1, cv2.LINE_AA)
        if drive_cmd is not None:
            cmd_color = (130, 235, 150) if engaged else (220, 200, 110)
            cv2.putText(canvas, f"S{drive_cmd.steer:+.2f} T{drive_cmd.throttle:.2f} B{drive_cmd.brake:.2f}",
                        (sx, sy + 208), cv2.FONT_HERSHEY_SIMPLEX, 0.40, cmd_color, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"FSD: {drive_cmd.state}", (sx, sy + 228),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, cmd_color, 1, cv2.LINE_AA)

    mode_label = f"{mode} | {drive_cmd.state}" if drive_cmd is not None else mode
    cv2.putText(canvas, mode_label, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (130, 235, 150) if engaged else (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, detail, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                (230, 230, 230), 1, cv2.LINE_AA)

    if snapper is not None:
        snapper.maybe_save(canvas, perception)
    if shadow is not None:
        shadow.push(
            canvas,
            human_ctrl=human_ctrl,
            ai_steer=ai_steer,
            ai_cue=perception.cue if perception is not None else "CLEAR",
            speed=perception.speed if perception is not None else 0.0,
            lane_offset=road.lane_offset if road is not None else None,
        )
    if recorder is not None:
        cipo = perception.cipo if perception is not None else None
        h_s = "" if human_ctrl is None else f"{human_ctrl[0]:.3f}"
        h_t = "" if human_ctrl is None else f"{human_ctrl[1]:.3f}"
        h_b = "" if human_ctrl is None else f"{human_ctrl[2]:.3f}"
        recorder.push(canvas, {
            "engaged": int(engaged),
            "fsd_state": drive_cmd.state if drive_cmd is not None else "",
            "reason": drive_cmd.reason if drive_cmd is not None else "",
            "steer": "" if drive_cmd is None else f"{drive_cmd.steer:.3f}",
            "throttle": "" if drive_cmd is None else f"{drive_cmd.throttle:.3f}",
            "brake": "" if drive_cmd is None else f"{drive_cmd.brake:.3f}",
            "target_speed": "" if drive_cmd is None else f"{drive_cmd.target_speed:.1f}",
            "speed": f"{perception.speed:.1f}" if perception is not None else "",
            "cue": perception.cue if perception is not None else "",
            "cipo_id": cipo.track_id if cipo is not None else "",
            "cipo_y": f"{perception.cipo_prox_y:.3f}" if perception is not None else "",
            "cipo_w": f"{perception.cipo_width:.3f}" if perception is not None else "",
            "cipo_ttc": "" if (cipo is None or cipo.ttc_s is None) else f"{cipo.ttc_s:.2f}",
            "gps_state": route_info.state if route_info is not None else "",
            "gps_heading": "" if (route_info is None or route_info.heading is None) else f"{route_info.heading:.1f}",
            "gps_bend": "" if route_info is None else f"{route_info.bend:.1f}",
            "lane_offset": "" if (road is None or road.lane_offset is None) else f"{road.lane_offset:.3f}",
            "dual_edge": "" if road is None else int(road.dual_edge),
            "drivable_ratio": "" if road is None else f"{road.drivable_ratio:.3f}",
            "human_steer": h_s,
            "human_thr": h_t,
            "human_brk": h_b,
        })

    # Check global F6 screenshot-to-clipboard hotkey before drawing the transient "COPIED!" badge.
    copied_now = pressed(COPY_KEY)
    if copied_now and copy_bgr_to_clipboard(canvas):
        _copied_until = time.perf_counter() + 1.0
        print("[COPIED] Drive debug copied to clipboard (Ctrl+V to paste)")

    if recorder is not None:
        cv2.circle(canvas, (canvas.shape[1] - 146, 15), 4, (59, 59, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, "REC", (canvas.shape[1] - 137, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (59, 59, 255), 1, cv2.LINE_AA)

    badge = "COPIED!" if time.perf_counter() < _copied_until else "F6: Copy SS"
    badge_color = (130, 235, 150) if badge == "COPIED!" else (140, 140, 140)
    cv2.putText(canvas, badge, (canvas.shape[1] - 96, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                badge_color, 1, cv2.LINE_AA)

    cv2.imshow(DEBUG_TITLE, canvas)
    _debug_opened = True
    _place_debug_beside(frame_region, canvas.shape[1], canvas.shape[0])

    if overlay is not None:
        road_path, road_rails = None, None
        ov_steer = None
        if drive_cmd is not None and drive_cmd.state != "HOLD":
            ov_steer = drive_cmd.steer
        elif road is not None:
            ov_steer = road.planned_steer
        if frame_region is not None and ov_steer is not None:
            from road import project_ground_ribbon
            fw_ov = max(1, frame_region[2] - frame_region[0])
            fh_ov = max(1, frame_region[3] - frame_region[1])
            _, c_pts, l_pts, r_pts = project_ground_ribbon(
                fw_ov, fh_ov, ov_steer,
                bend_deg=route_info.bend if route_info is not None else 0.0,
                vp=road.vp if road is not None else None,
            )
            if len(c_pts) >= 2:
                road_path = c_pts
                road_rails = (l_pts, r_pts)
        overlay.update(frame_region, overlay_player, overlay_target,
                       perception=perception, hud=hud_text,
                       road_path=road_path, road_rails=road_rails)

    # Pump OpenCV's Win32 message queue and forward function-key presses if Drive debug has focus.
    key = cv2.waitKeyEx(1)
    vk = key >> 16  # OpenCV Win32 puts function-key virtual codes in the high word.
    if vk == QUIT_KEY and overlay is not None:
        if not key_down(vk):  # Global poll handles physical presses that are still held down.
            overlay.toggle()
    elif (not route or follow) and key >= 0:
        handle_hotkey(vk, overlay)
    if key in (27, ord("q"), ord("Q")):  # Esc or Q while Drive debug is focused exits cleanly
        cv2.destroyWindow(DEBUG_TITLE)
    return key


def debug_frame(cam, hwnd, fresh=False):
    """Refresh chiaki-ng's client rectangle and grab a frame (cached or fresh)."""
    left, top, right, bottom = client_region(hwnd)
    if right <= left or bottom <= top:
        return None
    region = (left, top, right, bottom)
    return cam.grab_new(region) if fresh else cam.grab(region)


def debug_visible():
    """Return True while the OpenCV Drive debug window is still open."""
    try:
        return cv2.getWindowProperty(DEBUG_TITLE, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


# ---------------- driving & diagnostic modes ----------------
def route_preview(cam, hwnd, overlay, tracker=None, detector=None, road_seg=None,
                  snap_mode="cue", dualsense=None, shadow=None, auto_record=False):
    """Manual-only shadow mode: previews GPS, YOLO, and optional YOLOP road segmentation without a virtual pad."""
    from override import SessionRecorder

    if tracker is None:
        tracker = RouteTracker()
    snapper = None
    if detector is not None:
        snap_dir = os.path.join(SNAP_ROOT, f"{datetime.now().strftime('%Y-%m-%d')}_{snap_mode}")
        snapper = CueSnapper(out_dir=snap_dir, cooldown_s=1.0 if snap_mode == "green" else 1.2,
                             mode=snap_mode)
    recorder = SessionRecorder(tag="detect", fps=float(HZ)) if auto_record else None
    label = "Perception + Road + GPS" if road_seg is not None else (
        "Perception + GPS" if detector is not None else "GPS preview"
    )
    print(f"{label} in Manual. F12 toggles overlay | F9 rec | F6 copy SS"
          + (" | F7 save 5s clip" if shadow is not None else ""))
    if snapper is not None:
        print(f"Auto-saving {snap_mode.upper()} snapshots to ./{snapper.out_dir}")
    infer_ms, road_ms = [], []
    try:
        while True:
            t0 = time.perf_counter()
            if pressed(QUIT_KEY):
                if overlay is None:
                    break
                overlay.toggle()
            if pressed(REC_KEY):
                if recorder is None:
                    recorder = SessionRecorder(tag="detect_manual", fps=float(HZ))
                else:
                    recorder.close()
                    recorder = None
            if shadow is not None and pressed(KILL_KEY):
                shadow.save_clip("manual_mark")
            frame = debug_frame(cam, hwnd)
            info = tracker.update(minimap_crop(frame)) if frame is not None else None
            perc, road_res = None, None
            # Only run neural nets and draw overlays during active gameplay (minimap visible).
            if frame is not None and tracker.in_gameplay:
                heading = info.heading if (info is not None and info.heading is not None) else 0.0
                bend = info.bend if info is not None else 0.0
                if detector is not None:
                    perc = detector.step(frame, heading_deg=heading, bend_deg=bend)
                    infer_ms.append(perc.infer_ms)
                if road_seg is not None:
                    road_res = road_seg.step(frame, heading_deg=heading, bend_deg=bend)
                    road_ms.append(road_res.infer_ms)
            human_ctrl = dualsense.read() if dualsense is not None else None
            if road_res is not None:
                ai_steer = road_res.planned_steer
            elif info is not None and info.heading is not None:
                ai_steer = max(-0.65, min(0.65, info.heading * 0.014))
            else:
                ai_steer = None
            key = show_debug(frame, route=True, overlay=overlay, frame_region=cam.region,
                             route_info=info, tracker=tracker, perception=perc, road=road_res,
                             snapper=snapper, shadow=shadow, human_ctrl=human_ctrl,
                             ai_steer=ai_steer, recorder=recorder)
            if not debug_visible() or (overlay is None and key == (QUIT_KEY << 16)):
                break
            time.sleep(max(0.0, 1 / HZ - (time.perf_counter() - t0)))
    finally:
        if recorder is not None:
            recorder.close()
        if infer_ms:
            stats("YOLO inference", infer_ms)
        if road_ms:
            stats("YOLOP road seg", road_ms)
        if shadow is not None:
            shadow.print_summary()
        if snapper is not None and snapper.saved_count:
            print(f"Saved {snapper.saved_count} {snap_mode.upper()} snapshot(s) in ./{snapper.out_dir}")


def follow_test(cam, hwnd, overlay=None, seconds=FOLLOW_SECONDS, tracker=None,
                dualsense=None, shadow=None):
    """Closed-loop 20 Hz GPS steering test with bend slowdown, DualSense override, and arrival braking."""
    global quit_flag
    if tracker is None:
        tracker = RouteTracker()
    start = time.perf_counter()
    headings = []
    print(f"GPS follow test: {seconds:.0f} seconds, F7 or DualSense brake/steer to release")
    while engaged and (tick := time.perf_counter()) - start < seconds:
        # Instant physical DualSense brake/steer takeover disengages and saves a 5s clip.
        if dualsense is not None:
            why = dualsense.check_override()
            if why is not None:
                release(f"DualSense {why} override")
                if shadow is not None:
                    shadow.save_clip(f"dualsense_{why}")
                break

        # Use cached frames (fresh=False) so a stationary scene never trips the 300 ms watchdog.
        frame = debug_frame(cam, hwnd, fresh=False)
        if frame is not None:
            info = tracker.update(minimap_crop(frame))

            # Stop cleanly when we reach the waypoint; release immediately if the route is lost or behind us.
            if info.state == "ARRIVED":
                print("\n[ARRIVED] braking to a stop")
                hold(0.8, brake=0.7)
                release("waypoint reached")
                break
            if info.state == "UTURN":
                release("GPS route is behind the car (U-turn needed)")
                break
            if info.target is None or info.heading is None:
                release("GPS route lost")
                break

            # Proportional steering (Pure Pursuit) + rule-based speed modulation for turns/arrival.
            steer = max(-0.65, min(0.65, info.heading * 0.014))
            turn_severity = max(abs(info.heading), abs(info.bend))
            if info.state == "ARRIVING":
                throttle, brake = 0.0, 0.35
            elif turn_severity > 40:
                throttle, brake = 0.0, 0.25
            elif turn_severity > 20:
                throttle = 0.45 if (tick - start) % 1.0 < 0.45 else 0.0
                brake = 0.0
            else:
                throttle = 0.75 if (tick - start) % 1.0 < 0.55 else 0.0
                brake = 0.0

            # Optional physical R2 throttle nudge overrides throttle without disengaging.
            if dualsense is not None:
                nudge = dualsense.throttle_nudge()
                if nudge > throttle and brake == 0.0:
                    throttle = nudge

            if not send(steer=steer, throttle=throttle, brake=brake):
                if shadow is not None:
                    shadow.save_clip("kill_switch")
                break
            headings.append(info.heading)
            show_debug(frame, route=True, follow=True, overlay=overlay,
                       frame_region=cam.region, route_info=info, shadow=shadow, ai_steer=steer)
            if not debug_visible():
                quit_flag = True
                break
        time.sleep(max(0.0, 1 / HZ - (time.perf_counter() - tick)))
    if headings:
        print(f"GPS: {len(headings)} updates, first {headings[0]:+.0f} deg, "
              f"last {headings[-1]:+.0f} deg")


def fsd_loop(cam, hwnd, overlay, tracker, detector, road_seg, controller,
             dualsense=None, shadow=None, auto_record=False, record_tag="fsd"):
    """Milestone 4 continuous 20 Hz FSD loop (starts in Manual shadow mode; F8 engages live control).

    Runs GPS tracking, YOLO11n CIPO perception, optional YOLOP lane/road segmentation, and
    DrivingController continuously in both MANUAL and ENGAGED states.
    Recording lifecycle:
      - With --record: automatically starts a fresh recording on F8 engage and finalizes the MP4
        immediately when the route arrives or disengages (ready to review without closing the app).
      - Press F9 anytime to manually start or stop recording (works in both Manual and Engaged).
    """
    from controller import play_chime
    from override import SessionRecorder

    global quit_flag
    rec_hint = "auto-rec on F8 | F9 manual rec" if auto_record else "F9 manual rec"
    print(f"FSD ({controller.profile.name} profile) ready in MANUAL shadow mode.")
    print(f"Verify live signals first -> F8 engage | F7/DualSense disengage | {rec_hint} | F6 copy SS | F12 overlay")

    infer_ms, road_ms, tick_ms = [], [], []
    was_engaged = False
    recorder = None
    manual_rec = False
    last_vp = None
    last_steer = 0.0

    def _stop_rec():
        nonlocal recorder, manual_rec
        if recorder is not None:
            recorder.close()
            recorder = None
        manual_rec = False

    try:
        while not quit_flag:
            t0 = time.perf_counter()
            clip_saved = False
            stop_auto_rec = False

            # Manual F9 toggle starts or finalizes a session recording at any time.
            if pressed(REC_KEY):
                if recorder is None:
                    recorder = SessionRecorder(tag=f"{record_tag}_manual", fps=float(HZ))
                    manual_rec = True
                else:
                    _stop_rec()

            # Detect F8 engage / external F7 or watchdog disengage transitions for audio cues, clips, and auto-rec.
            if engaged and not was_engaged:
                controller.reset()
                play_chime("engage")
                if auto_record and recorder is None:
                    recorder = SessionRecorder(tag=record_tag, fps=float(HZ))
                    manual_rec = False
            elif not engaged and was_engaged:
                play_chime("disengage")
                if shadow is not None:
                    shadow.save_clip("disengage")
                    clip_saved = True
                if recorder is not None and not manual_rec:
                    stop_auto_rec = True
            was_engaged = engaged

            # Instant physical DualSense takeover while engaged (always checked before sending input).
            if engaged and dualsense is not None:
                why = dualsense.check_override()
                if why is not None:
                    release(f"DualSense {why} override")
                    play_chime("disengage")
                    if shadow is not None:
                        shadow.save_clip(f"dualsense_{why}")
                    was_engaged = False
                    clip_saved = True
                    if recorder is not None and not manual_rec:
                        stop_auto_rec = True

            # Grab latest frame (fresh=False prevents stationary scenes from tripping the 300 ms watchdog).
            frame = debug_frame(cam, hwnd, fresh=False)
            info = tracker.update(minimap_crop(frame)) if frame is not None else None
            perc, road_res = None, None
            in_game = frame is not None and tracker.in_gameplay
            if in_game:
                heading = info.heading if (info is not None and info.heading is not None) else 0.0
                bend = info.bend if info is not None else 0.0
                perc = detector.step(frame, heading_deg=heading, bend_deg=bend, vp=last_vp, steer=last_steer)
                infer_ms.append(perc.infer_ms)
                if road_seg is not None:
                    road_res = road_seg.step(frame, heading_deg=heading, bend_deg=bend)
                    last_vp = road_res.vp
                    road_ms.append(road_res.infer_ms)

            # Plan the next lateral + longitudinal command even in Manual so Drive debug previews it live.
            cmd = controller.step(
                info, perc, road=road_res,
                frame_shape=frame.shape if frame is not None else None,
                in_gameplay=in_game, now=t0,
            )
            last_steer = cmd.steer if in_game else 0.0

            # Transmit to the virtual Xbox pad ONLY while engaged and cleared by safety checks.
            if engaged:
                if cmd.release_reason is not None:
                    release(cmd.release_reason)
                    play_chime("disengage")
                    if shadow is not None and not clip_saved and cmd.state != "ARRIVED":
                        shadow.save_clip(cmd.release_reason)
                    was_engaged = False
                    if recorder is not None and not manual_rec:
                        stop_auto_rec = True
                else:
                    throttle = cmd.throttle
                    # Allow physical R2 nudge to gently boost speed without disengaging (never overrides brake).
                    if dualsense is not None and cmd.brake == 0.0 and cmd.state != "STOP_HOLD":
                        nudge = dualsense.throttle_nudge()
                        if nudge > throttle:
                            throttle = nudge
                    # Never push right-stick camera pan (`cam_rx=0.0`): under ~300 ms latency, active
                    # camera control fights GTA 6's built-in auto-follow and creates oscillation.
                    # Instead, read-only `car_yaw` unwinds steering as soon as the car aligns with
                    # the street so the game's own camera smoothly catches up on its own.
                    if not send(steer=cmd.steer, throttle=throttle, brake=cmd.brake, cam_rx=0.0):
                        play_chime("disengage")
                        if shadow is not None and not clip_saved:
                            shadow.save_clip("kill_switch")
                        was_engaged = False
                        if recorder is not None and not manual_rec:
                            stop_auto_rec = True

            human_ctrl = dualsense.read() if dualsense is not None else None
            show_debug(
                frame, route=True, follow=True, overlay=overlay, frame_region=cam.region,
                route_info=info, tracker=tracker, perception=perc, road=road_res,
                shadow=shadow, human_ctrl=human_ctrl, ai_steer=cmd.steer,
                drive_cmd=cmd, recorder=recorder,
            )
            # Finalize auto-recording right after capturing the disengage/arrival frame so MP4 is ready immediately.
            if stop_auto_rec:
                _stop_rec()
            if not debug_visible():
                quit_flag = True
                break

            elapsed = time.perf_counter() - t0
            tick_ms.append(elapsed * 1000.0)
            time.sleep(max(0.0, 1 / HZ - elapsed))
    finally:
        _stop_rec()
        if infer_ms:
            stats("YOLO inference", infer_ms)
        if road_ms:
            stats("YOLOP road seg", road_ms)
        if tick_ms:
            stats("FSD full tick", tick_ms)
        if shadow is not None:
            shadow.print_summary()


def drive_test(cam, skip_brake=False, throttle=0.5, debug_hwnd=None):
    """Run the fixed open-loop SCRIPT (straight, left, right, brake) and report capture/loop timing."""
    cap_ms, loop_ms = [], []
    steps = SCRIPT[:-1] if skip_brake else SCRIPT
    for secs, steer, brk in steps:
        thr = 0.0 if brk else throttle
        print(f"steer {steer:+.1f}  throttle {thr:.2f}  brake {brk:.1f}  for {secs}s")
        end = time.perf_counter() + secs
        while time.perf_counter() < end:
            t0 = time.perf_counter()
            frame = debug_frame(cam, debug_hwnd) if debug_hwnd else cam.grab_new()
            t1 = time.perf_counter()
            if not send(steer, thr, brk):
                stats("capture", cap_ms)
                stats("PC loop", loop_ms)
                return
            t2 = time.perf_counter()
            cap_ms.append((t1 - t0) * 1000)
            loop_ms.append((t2 - t0) * 1000)
            if debug_hwnd:
                show_debug(frame, cap_ms[-1], loop_ms[-1])
            time.sleep(max(0.0, 1 / HZ - (time.perf_counter() - t0)))
    stats("capture", cap_ms)
    stats("PC loop", loop_ms)


def latency_test(cam, trials):
    """Measure end-to-end input-to-pixel latency by tapping OPTIONS and timing the pause-menu change."""
    results = []
    for i in range(trials):
        if not hold(1.5):
            break
        # Grab a clean reference frame right before sending the OPTIONS button tap.
        ref = None
        while ref is None:
            if not send():
                break
            ref = cam.grab_new()
        if ref is None:
            break
        ref = small_gray(ref)

        # Tap OPTIONS for 100 ms and poll fresh frames until mean grayscale diff exceeds DIFF_THRESHOLD.
        t0 = time.perf_counter()
        lat, max_d = None, 0.0
        while time.perf_counter() - t0 < 2.0:
            if not send(options=time.perf_counter() - t0 < 0.1):
                break
            frame = cam.grab_new()
            if frame is None:
                time.sleep(0.001)
                continue
            d = float(np.mean(cv2.absdiff(small_gray(frame), ref)))
            max_d = max(max_d, d)
            if d > DIFF_THRESHOLD:
                lat = (time.perf_counter() - t0) * 1000
                break
        if not engaged:
            break
        if lat is None:
            print(f"trial {i + 1}: no change detected (max diff {max_d:.1f})")
        else:
            results.append(lat)
            print(f"trial {i + 1}: {lat:.0f} ms (diff {max_d:.1f})")

        # Close the pause menu again before starting the next trial.
        if not (hold(1.0) and hold(0.1, options=True) and hold(0.5)):
            break
    stats("end-to-end (input -> visible change)", results)


def main():
    """Parse CLI flags, attach to chiaki-ng + optional overlay, and run the requested mode."""
    global pad, quit_flag, vg
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["drive", "throttle", "latency", "route", "detect", "follow", "fsd"])
    ap.add_argument("--no-brake", action="store_true", help="skip the final L2 hold in drive mode")
    ap.add_argument("--drive-throttle", type=float, default=0.5,
                    help="RT level from 0 to 1 in drive mode (default 0.5)")
    ap.add_argument("--debug", action="store_true", help="show a separate capture preview in drive mode")
    ap.add_argument("--no-overlay", action="store_true", help="only show Drive debug in route, follow, and fsd modes")
    ap.add_argument("--seconds", type=float, default=FOLLOW_SECONDS,
                    help=f"follow test duration in seconds (default {FOLLOW_SECONDS:g})")
    ap.add_argument("--weights", default="yolo11n.pt",
                    help="YOLO weights for detect/fsd mode (e.g. yolo11n.pt or yolo11s.pt)")
    ap.add_argument("--road", action="store_true",
                    help="enable YOLOP drivable-area & lane segmentation in detect mode")
    ap.add_argument("--hood-cam", action="store_true",
                    help="tune road segmentation & ego filter for hood/dashcam view")
    ap.add_argument("--profile", choices=["chill", "standard"], default="chill",
                    help="FSD speed & smoothness profile (default: chill)")
    ap.add_argument("--no-nudge", action="store_true",
                    help="disable cautious stationary-blocker go-around in fsd mode")
    ap.add_argument("--no-lanes", action="store_true",
                    help="skip YOLOP lane segmentation in fsd mode (fast ~18 ms GPS + YOLO CIPO A/B mode)")
    ap.add_argument("--record", action="store_true",
                    help="record the full fsd/detect session as MP4 + trace.csv in data/recordings/sessions/")
    ap.add_argument("--snap-mode", choices=["cue", "green"], default="cue",
                    help="auto-snapshot trigger in detect mode: 'cue' (CAUTION/BRAKE) or 'green' (any green box)")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--window", default="chiaki", help="substring of the stream window title")
    args = ap.parse_args()
    if not 0.0 <= args.drive_throttle <= 1.0:
        ap.error("--drive-throttle must be between 0 and 1")
    if args.debug and args.mode != "drive":
        ap.error("--debug is only available in drive mode")

    # Locate chiaki-ng and initialize GPU screen capture + optional transparent GPS overlay.
    hwnd, title = find_window(args.window)
    region = client_region(hwnd)
    print(f"Window: {title!r}  region {region}")
    cam = Grabber(region)

    follow = args.mode == "follow"
    route = args.mode == "route"
    detect = args.mode == "detect"
    fsd = args.mode == "fsd"
    preview = args.debug or follow or route or detect or fsd
    overlay = None
    if (follow or route or detect or fsd) and not args.no_overlay:
        try:
            from gps_overlay import GpsOverlay
            overlay = GpsOverlay(hwnd)
        except (ImportError, OSError, RuntimeError) as error:
            print(f"GPS overlay unavailable ({error}); using Drive debug")

    tracker = RouteTracker()
    dualsense = None
    shadow = None
    if detect or follow or fsd:
        from override import DualSenseMonitor, ShadowRecorder
        dualsense = DualSenseMonitor()
        shadow = ShadowRecorder()
    try:
        # Route and detect modes stay purely read-only: never create a virtual controller.
        if route or detect:
            detector = None
            road_seg = None
            if detect:
                from perception import Perception
                detector = Perception(weights=args.weights, filter_ego=not args.hood_cam)
                if args.road:
                    from road import RoadSegmenter
                    road_seg = RoadSegmenter(chase_cam=not args.hood_cam)
            route_preview(cam, hwnd, overlay, tracker=tracker, detector=detector,
                          road_seg=road_seg, snap_mode=args.snap_mode,
                          dualsense=dualsense, shadow=shadow, auto_record=args.record)
            return

        # Active modes create the virtual Xbox pad and start the independent safety watcher thread.
        import vgamepad as vg

        pad = vg.VX360Gamepad()
        key_watcher = threading.Thread(target=watcher, args=(overlay,), daemon=True)
        key_watcher.start()
        print(f"Virtual pad ready. F8 engage | F7 release | F12 {'toggle overlay' if overlay else 'quit'}")

        # FSD mode starts immediately in live Manual shadow mode (YOLO + optional YOLOP + GPS + controller).
        if fsd:
            from controller import DrivingController
            from perception import Perception

            detector = Perception(weights=args.weights, filter_ego=not args.hood_cam)
            road_seg = None
            if not args.no_lanes:
                from road import RoadSegmenter
                road_seg = RoadSegmenter(chase_cam=not args.hood_cam)
            controller = DrivingController(profile=args.profile, allow_nudge=not args.no_nudge)
            suffix = "_nolanes" if args.no_lanes else ""
            rec_tag = f"fsd_{args.profile}{suffix}"
            fsd_loop(cam, hwnd, overlay, tracker=tracker, detector=detector, road_seg=road_seg,
                     controller=controller, dualsense=dualsense, shadow=shadow,
                     auto_record=args.record, record_tag=rec_tag)
            return

        # Wait in Manual until F8 engages (keeping Drive debug and the overlay live while waiting).
        while not engaged and not quit_flag:
            if preview:
                show_debug(debug_frame(cam, hwnd), route=follow, follow=follow,
                           overlay=overlay, frame_region=cam.region, tracker=tracker)
                if follow and not debug_visible():
                    return
            time.sleep(0.05)
        if quit_flag:
            return

        if args.mode == "drive":
            drive_test(cam, skip_brake=args.no_brake, throttle=args.drive_throttle,
                       debug_hwnd=hwnd if args.debug else None)
        elif follow:
            follow_test(cam, hwnd, overlay, seconds=args.seconds, tracker=tracker,
                        dualsense=dualsense, shadow=shadow)
            # After follow finishes or releases, drop safely back into manual route preview.
            if not quit_flag:
                release("test finished")
                quit_flag = True
                key_watcher.join()
                pad = None
                route_preview(cam, hwnd, overlay, tracker=tracker)
        elif args.mode == "throttle":
            print("Virtual RT/R2 at 100% for 1 second")
            hold(1.0, throttle=1.0)
        else:
            latency_test(cam, args.trials)
    finally:
        # Always reset the virtual controller and close windows cleanly, even on errors or Ctrl+C.
        if pad is not None:
            release("test finished")
        quit_flag = True
        if overlay is not None:
            overlay.close()
        if preview:
            cv2.destroyAllWindows()
            _debug_opened = False


if __name__ == "__main__":
    main()
