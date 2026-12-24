"""
perception.py - Milestone 2: YOLO nano (FP16) vehicle detection, tracking, and CIPO selection.

Runs pretrained YOLO11n at 16:9 (640x384, FP16) on GTX 1660 Super within the 50 ms budget,
tracks vehicles across frames with a lightweight IoU tracker, estimates Time-To-Collision (TTC)
from bounding-box growth + lead brake-light cues, and selects the Closest In-Path Object (CIPO).
"""
from dataclasses import dataclass
import time

import cv2
import numpy as np


# COCO class IDs relevant to road perception.
VEHICLE_CLASSES = {1: "bike", 2: "car", 3: "moto", 5: "bus", 7: "truck"}
PEDESTRIAN_CLASSES = {0: "person"}
ROAD_CLASSES = {**VEHICLE_CLASSES, **PEDESTRIAN_CLASSES}
ROAD_CLASS_IDS = sorted(ROAD_CLASSES.keys())

# Longitudinal proximity/TTC thresholds (calibrated from live GTA chase-cam data).
# At higher road-flow speed, BRAKE thresholds shift earlier to leave room for ~300 ms latency.
BRAKE_PROX_Y = 0.56       # slow-speed lead box bottom (y2 / frame_h) -> BRAKE
BRAKE_MIN_WIDTH = 0.060   # ignore tiny distant/hill-crest cars (<6.0% of frame width) for prox_y BRAKE
BRAKE_WIDTH = 0.105       # slow-speed lead box width  (bw / frame_w) -> BRAKE
BRAKE_TTC_S = 2.2         # monocular time-to-collision (seconds) -> BRAKE (only when w >= TTC_MIN_WIDTH)
TTC_MIN_WIDTH = 0.065     # ignore noisy TTC on distant/cross-street parked cars (<6.5% of frame width)
CIPO_MIN_CONF = 0.32      # require stronger confidence inside CIPO to prevent hood-sliver false brakes

CAUTION_PROX_Y = 0.49     # lead box bottom (y2 / frame_h) -> CAUTION (when width >= CAUTION_MIN_WIDTH)
CAUTION_MIN_WIDTH = 0.045 # ignore tiny distant horizon/parked cars (<4.5% of frame width)
CAUTION_WIDTH = 0.060     # lead box width  (bw / frame_w) -> CAUTION
CAUTION_TTC_S = 3.5       # monocular time-to-collision (seconds) -> CAUTION


@dataclass
class TrackedObject:
    """One tracked road user in full-frame pixel coordinates."""
    track_id: int
    cls_name: str
    conf: float
    box: tuple[int, int, int, int]   # (x1, y1, x2, y2) in full game-frame pixels
    ttc_s: float | None = None       # estimated seconds to collision (None if not closing)
    brake_lights: bool = False       # True when bright red tail-lights are detected on CIPO
    in_path: bool = False            # True if bottom-center lies inside the forward corridor
    is_cipo: bool = False            # True for the single closest in-path lead object


@dataclass
class PerceptionResult:
    """Output of one perception tick (detections, selected lead vehicle, corridor, and timing)."""
    objects: list[TrackedObject]
    cipo: TrackedObject | None
    corridor: list[tuple[int, int]]  # curved forward corridor polygon [(x, y), ...]
    cue: str                         # CLEAR | CAUTION | BRAKE
    infer_ms: float                  # YOLO GPU inference time in milliseconds
    speed: float = 0.0               # relative road-flow speed index (0 = stopped, ~100 = highway)
    cipo_prox_y: float = 0.0         # CIPO box bottom y2 / frame_h (for braking calibration)
    cipo_width: float = 0.0          # CIPO box width bw / frame_w (for braking calibration)


def _box_iou(a, b):
    """Compute Intersection-over-Union (0..1) between two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _is_ego_vehicle(box, frame_w, frame_h):
    """Filter out our own car in GTA's third-person chase camera, HUD minimap, and flat hood slivers.

    In chase cam, the player's car sits large and centered near the bottom of the screen.
    We also reject detections sitting inside the bottom-left minimap rectangle and
    paper-thin horizontal slivers (bw/bh > 3.0) caused by YOLO partial-hood/guardrail hits.
    """
    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5 / frame_w
    cy = (y1 + y2) * 0.5 / frame_h
    bw = (x2 - x1) / frame_w
    bh = (y2 - y1) / frame_h
    bottom = y2 / frame_h
    # Exclude the bottom-left minimap HUD (YOLO occasionally boxes it as a car).
    if cx < 0.21 and cy > 0.78:
        return True
    # Reject flat horizontal slivers (e.g. own-car roof/hood edge or guardrail strip).
    if bh < 0.022 or ((x2 - x1) / max(1, y2 - y1)) > 3.0:
        return True
    # Cover both large sedans and smaller sports cars when GTA chase cam pulls back at speed.
    if bottom >= 0.72 and 0.36 <= cx <= 0.64 and bw >= 0.12:
        return True
    return bottom > 0.76 and 0.30 <= cx <= 0.70 and (bw > 0.16 or bh > 0.22)


def forward_corridor(frame_w, frame_h, heading_deg=0.0, bend_deg=0.0, steer=None,
                     car_yaw=0.0, steps=8):
    """Build a smooth curved perspective CIPO corridor polygon matching GTA 6's real turning arc.

    Uses a progressive quadratic centerline dx(t) = (s1 + yaw_shift)*t + s2*t^2 so:
      - On straights and gentle lane trims (|steer| <= 0.20, |car_yaw| < 8 deg), the corridor
        stays nearly straight just like the car's actual physical path (R ~ 140 m).
      - When the car finishes turning ahead of GTA's lagging chase camera (|car_yaw| >= 8 deg),
        `yaw_shift` aims the corridor out of the car's actual turned nose instead of straight into
        the lagging camera's view (eliminating false post-turn STOP_HOLDs and catching threats in
        front of the turned bumper).
      - In real sharp turns (|steer| >= 0.35), s2 progressively bends the far tip into the turn.
    """
    h = heading_deg or 0.0
    b = bend_deg or 0.0
    if steer is not None:
        # Progressive curve matching our empirically calibrated GTA 6 bicycle-model curvature:
        # tiny bend at |S|=0.15, modest at 0.30, crisp curve in real 90-deg turns (0.55..0.65).
        as_ = min(abs(steer), 0.85)
        sgn = 1.0 if steer >= 0.0 else -1.0
        s1_frac = float(np.interp(as_, [0.0, 0.18, 0.35, 0.60, 0.80], [0.0, 0.005, 0.025, 0.070, 0.110]))
        s2_frac = float(np.interp(as_, [0.0, 0.18, 0.35, 0.60, 0.80], [0.0, 0.015, 0.070, 0.210, 0.280]))
        s1 = sgn * s1_frac * frame_w
        s2 = sgn * s2_frac * frame_w
    elif abs(h) > 110.0:
        s1, s2 = 0.0, 0.0
    else:
        ah = min(abs(h), 65.0)
        sgn_h = 1.0 if h >= 0.0 else -1.0
        s1 = sgn_h * float(np.interp(ah, [0.0, 18.0, 35.0, 60.0], [0.0, 0.010, 0.040, 0.085])) * frame_w
        ab = min(abs(b), 55.0)
        sgn_b = 1.0 if b >= 0.0 else -1.0
        s2 = sgn_b * float(np.interp(ab, [0.0, 20.0, 40.0, 55.0], [0.0, 0.015, 0.065, 0.110])) * frame_w

    # Aim corridor along the car's actual turned nose when GTA's chase camera lags behind
    # (|car_yaw| >= 8 deg deadzone keeps straightaways 100% untouched).
    ay = abs(float(car_yaw or 0.0))
    if ay >= 8.0:
        eff_yaw = (1.0 if car_yaw >= 0.0 else -1.0) * (ay - 8.0)
        yaw_shift = float(np.clip((eff_yaw / 74.0) * 0.62, -0.32, 0.32)) * frame_w
    else:
        yaw_shift = 0.0

    near_y = frame_h * 0.78
    far_y = frame_h * 0.46
    # Match the ego car's actual lane width closely so adjacent-lane cars beside our fenders don't clip in.
    near_half = frame_w * 0.105
    # Slightly tighten the far corridor tip during turns to avoid clipping adjacent oncoming traffic.
    turn_amt = abs(steer) * 1.4 if steer is not None else max(abs(h), abs(b)) / 35.0
    turn_tight = 1.0 - 0.18 * min(1.0, max(turn_amt, ay / 40.0))
    far_half = frame_w * 0.052 * turn_tight
    cx = frame_w * 0.5

    left_edge, right_edge = [], []
    for i in range(steps + 1):
        t = i / steps
        y = round(near_y + (far_y - near_y) * t)
        half = near_half * (1.0 - t) + far_half * t
        center = cx + (s1 + yaw_shift) * t + s2 * (t * t)
        left_edge.append((round(center - half), y))
        right_edge.append((round(center + half), y))
    return left_edge + list(reversed(right_edge))


def _point_in_poly(pt, poly):
    """Return True if 2D point (x, y) is inside or on the boundary of polygon `poly`."""
    contour = np.array(poly, dtype=np.int32)
    return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0


def _detect_brake_lights(frame_rgb, box):
    """Heuristic check for bright saturated red brake lights on a lead vehicle's rear bumper."""
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 16:
        return False
    # Tail lights typically sit in the middle-to-lower band of a rear-facing car box.
    band = frame_rgb[y1 + round(bh * 0.32):y1 + round(bh * 0.72), x1:x2]
    if band.size == 0:
        return False
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    # Red wraps around Hue 0/180 in OpenCV HSV; require high saturation and brightness.
    red1 = cv2.inRange(hsv, (0, 155, 170), (10, 255, 255))
    red2 = cv2.inRange(hsv, (170, 155, 170), (180, 255, 255))
    red_ratio = float(np.mean((red1 | red2) > 0))
    return red_ratio >= 0.035


class _Track:
    """Internal per-object temporal state used by VehicleTracker."""

    def __init__(self, track_id, cls_name, conf, box, now):
        self.track_id = track_id
        self.cls_name = cls_name
        self.conf = conf
        self.box = [float(v) for v in box]
        self.height_ema = float(max(1, box[3] - box[1]))
        self.dh_dt = 0.0           # smoothed box-height growth rate (pixels/sec)
        self.last_t = now
        self.misses = 0
        self.hits = 1              # consecutive/total matched frames (suppresses 1-frame noise)

    def update(self, cls_name, conf, box, now):
        """Smooth box coordinates and update height growth rate for monocular TTC estimation."""
        dt = max(1e-3, now - self.last_t)
        self.cls_name = cls_name
        self.conf = conf
        # Light EMA smoothing reduces single-frame YOLO jitter without adding lag.
        self.box = [old * 0.35 + new * 0.65 for old, new in zip(self.box, box)]
        new_h = float(max(1, self.box[3] - self.box[1]))
        inst_dh_dt = (new_h - self.height_ema) / dt
        self.dh_dt = self.dh_dt * 0.65 + inst_dh_dt * 0.35
        self.height_ema = new_h
        self.last_t = now
        self.misses = 0
        self.hits += 1

    def ttc_seconds(self):
        """Estimate monocular Time-To-Collision: TTC = height / (d(height)/dt).

        Because apparent pixel height scales as 1 / distance, dividing current height
        by its positive growth rate approximates seconds until impact without radar/depth.
        """
        if self.dh_dt <= 2.5:  # ignore tiny noise or receding vehicles
            return None
        ttc = self.height_ema / self.dh_dt
        return ttc if 0.1 <= ttc <= 10.0 else None


class VehicleTracker:
    """Lightweight IoU multi-object tracker with short occlusion memory."""

    def __init__(self, iou_thresh=0.25, max_misses=4):
        """Configure IoU matching threshold and how many missed frames a track survives."""
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self._next_id = 1
        self._tracks: list[_Track] = []

    def update(self, detections, now):
        """Match new `(cls_name, conf, box)` detections to existing tracks and return active objects."""
        used_dets = set()
        used_tracks = set()

        # Greedy best-IoU matching between existing tracks and current-frame detections.
        pairs = []
        for ti, tr in enumerate(self._tracks):
            for di, (_, _, dbox) in enumerate(detections):
                iou = _box_iou(tr.box, dbox)
                if iou >= self.iou_thresh:
                    pairs.append((iou, ti, di))
        pairs.sort(reverse=True)

        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            cls_name, conf, dbox = detections[di]
            self._tracks[ti].update(cls_name, conf, dbox, now)
            used_tracks.add(ti)
            used_dets.add(di)

        # Age unmatched tracks and prune any that vanished for too long.
        alive = []
        for ti, tr in enumerate(self._tracks):
            if ti in used_tracks:
                alive.append(tr)
            else:
                tr.misses += 1
                if tr.misses <= self.max_misses:
                    alive.append(tr)

        # Spawn fresh track IDs for unmatched detections.
        for di, (cls_name, conf, dbox) in enumerate(detections):
            if di not in used_dets:
                alive.append(_Track(self._next_id, cls_name, conf, dbox, now))
                self._next_id += 1

        self._tracks = alive
        # Emit confirmed tracks (or high-confidence new detections) to suppress 1-frame night noise.
        return [
            TrackedObject(
                track_id=tr.track_id,
                cls_name=tr.cls_name,
                conf=tr.conf,
                box=tuple(round(v) for v in tr.box),
                ttc_s=tr.ttc_seconds(),
            )
            for tr in self._tracks
            if tr.misses == 0 and (tr.hits >= 2 or tr.conf >= 0.35)
        ]


class RoadSpeedEstimator:
    """Estimates forward speed in ~km/h using below-horizon Radial Visual Odometry + minimap floor.

    Primary sensor: tracks 60-80 sharp 2D corners (lane dashes, curbs, road edges, guardrails)
    strictly BELOW the horizon (`y=0.54..0.86`, excluding YOLO vehicle boxes & minimap) moving
    radially outward from the vanishing point. Left/right medians cancel pure camera panning.

    Backup floor: measures downward scroll of the bottom-left GTA minimap (~0.3 ms CPU). If a
    dark tunnel, shadow, or night road temporarily wipes out road texture, the minimap floor
    prevents `speed` from collapsing to ~10 km/h and tricking the controller into full throttle.
    """

    VO_SCALE = 62.0          # calibrated for y_top=0.54 below-horizon road corners (~km/h)
    MM_FLOOR_SCALE = 440.0   # conservative minimap-heights/sec -> km/h floor for dark/shadow roads

    def __init__(self, work_size=(400, 225)):
        """Pre-build the below-horizon roadside ROI mask and minimap phase-correlation window."""
        self.work_w, self.work_h = work_size
        self.vp_x = self.work_w * 0.50
        self.vp_y = self.work_h * 0.44  # approximate horizon vanishing point (Focus of Expansion)

        # Sample symmetric left/right road bands strictly below the horizon (y=0.54..0.78) so
        # distant skyline buildings never dilute speed and pure horizontal camera pan cancels cleanly.
        mask = np.zeros((self.work_h, self.work_w), dtype=np.uint8)
        mask[int(self.work_h * 0.54):int(self.work_h * 0.78),
             int(self.work_w * 0.04):int(self.work_w * 0.34)] = 255
        mask[int(self.work_h * 0.54):int(self.work_h * 0.78),
             int(self.work_w * 0.66):int(self.work_w * 0.96)] = 255
        mask[int(self.work_h * 0.76):, :int(self.work_w * 0.24)] = 0
        self._base_mask = mask

        # Minimap scroll backup patches (fixed 48x52 size on left/right of the minimap player arrow).
        self._mm_hann = cv2.createHanningWindow((48, 52), cv2.CV_32F)
        self._prev_mm = None

        self._prev_gray = None
        self._prev_t = None
        self._prev_frame_ref = None
        self._zero_ticks = 0
        self._low_streak = 0
        self.speed_ema = 0.0

    def _extract_mm_patches(self, frame_rgb):
        """Crop left and right road strips from the bottom-left GTA minimap for the night/tunnel floor."""
        fh, fw = frame_rgb.shape[:2]
        mm = frame_rgb[round(0.80 * fh):round(0.98 * fh), round(0.015 * fw):round(0.195 * fw)]
        if mm.shape[0] < 20 or mm.shape[1] < 20:
            return None
        gray = cv2.cvtColor(mm, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        return small[14:66, 12:60], small[14:66, 100:148]

    def update(self, frame_rgb, now, vehicle_boxes=None, vp=None):
        """Update and return smoothed forward speed (~km/h), masking out detected vehicles.

        When live horizon `vp=(vp_x_norm, vp_y_norm)` from YOLOP dual-lane intersection is
        provided, updates the Focus of Expansion so radial VO adapts cleanly to hills and
        different GTA camera heights (Medium vs High).
        """
        if vp is not None:
            self.vp_x = self.work_w * float(np.clip(vp[0], 0.38, 0.62))
            self.vp_y = self.work_h * float(np.clip(vp[1], 0.34, 0.52))
        # dxcam repeats the exact same array object when the screen is static; skip to avoid false 0s.
        if frame_rgb is self._prev_frame_ref:
            if self._prev_t is not None and now - self._prev_t > 0.30:
                self._zero_ticks += 1
                self.speed_ema = 0.0 if self._zero_ticks >= 2 else self.speed_ema * 0.5
            return self.speed_ema

        fh, fw = frame_rgb.shape[:2]
        small = cv2.resize(frame_rgb, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        mm_patches = self._extract_mm_patches(frame_rgb)

        # Skip 1-frame duplicate Chiaki-ng decoded video frames (new buffer, identical pixels) so
        # they don't inject fake 0 km/h dips while cruising; still snap to 0 if genuinely parked.
        if self._prev_gray is not None:
            if float(np.mean(cv2.absdiff(gray, self._prev_gray))) < 0.55:
                if self._prev_t is not None and now - self._prev_t > 0.30:
                    self._zero_ticks += 1
                    if self._zero_ticks >= 2:
                        self.speed_ema = 0.0
                return self.speed_ema

        if self._prev_gray is not None and self._prev_t is not None:
            dt = now - self._prev_t
            if 0.01 <= dt <= 0.5:
                vo_kmh = None
                # Mask out detected vehicles so passing cars never inject bogus corner velocities.
                mask = self._base_mask
                if vehicle_boxes:
                    mask = self._base_mask.copy()
                    sx, sy = self.work_w / max(1, fw), self.work_h / max(1, fh)
                    for x1, y1, x2, y2 in vehicle_boxes:
                        mx1 = max(0, int(x1 * sx) - 4)
                        my1 = max(0, int(y1 * sy) - 4)
                        mx2 = min(self.work_w, int(x2 * sx) + 4)
                        my2 = min(self.work_h, int(y2 * sy) + 4)
                        mask[my1:my2, mx1:mx2] = 0

                # 1. Below-horizon Shi-Tomasi corners + Lucas-Kanade sparse optical flow.
                pts = cv2.goodFeaturesToTrack(
                    self._prev_gray, maxCorners=80, qualityLevel=0.03, minDistance=7, mask=mask
                )
                if pts is not None and len(pts) >= 6:
                    nxt, st, err = cv2.calcOpticalFlowPyrLK(
                        self._prev_gray, gray, pts, None, winSize=(17, 17), maxLevel=3
                    )
                    good = (st.ravel() == 1) & (err.ravel() < 25.0)
                    if int(np.sum(good)) >= 5:
                        p0 = pts[good].reshape(-1, 2)
                        p1 = nxt[good].reshape(-1, 2)
                        flow = p1 - p0
                        rx = p0[:, 0] - self.vp_x
                        ry = p0[:, 1] - self.vp_y
                        r = np.hypot(rx, ry)
                        valid = r > (self.work_w * 0.12)
                        if int(np.sum(valid)) >= 4:
                            rx, ry, r, flow = rx[valid], ry[valid], r[valid], flow[valid]
                            # Cancel pure horizontal chase-camera yaw pan before computing radial
                            # expansion: for forward motion left/right flow_x are equal and opposite,
                            # so 0.5*(med_left_fx + med_right_fx) isolates pure camera pan even when
                            # corner counts or roadside wall distances are asymmetric during turns.
                            left_m = rx < 0
                            right_m = rx > 0
                            has_both = int(np.sum(left_m)) >= 2 and int(np.sum(right_m)) >= 2
                            pan_x_px_s = 0.0
                            fx_corr = flow[:, 0]
                            if has_both:
                                pan_x = 0.5 * (
                                    float(np.median(flow[left_m, 0]))
                                    + float(np.median(flow[right_m, 0]))
                                )
                                pan_x_px_s = abs(pan_x) / dt
                                fx_corr = flow[:, 0] - pan_x

                            rad_rate = (fx_corr * rx + flow[:, 1] * ry) / (r * r * dt)
                            l_rates = rad_rate[left_m]
                            r_rates = rad_rate[right_m]
                            side_meds = []
                            if len(l_rates) >= 2:
                                side_meds.append(float(np.median(l_rates)))
                            if len(r_rates) >= 2:
                                side_meds.append(float(np.median(r_rates)))
                            if side_meds:
                                # Averaging left & right medians cancels residual pan/asymmetry.
                                vo_kmh = max(0.0, float(np.mean(side_meds))) * self.VO_SCALE
                                # Guard against hard-yaw turn spikes (one side close to a wall or
                                # unbalanced points): cap upward jump tightly during strong yaw.
                                if (not has_both) or pan_x_px_s > 45.0:
                                    vo_kmh = min(vo_kmh, self.speed_ema + 5.0)
                                elif len(side_meds) == 2 and abs(side_meds[0] - side_meds[1]) > 0.75:
                                    vo_kmh = min(vo_kmh, self.speed_ema + 6.0)

                # 2. Backup minimap scroll floor (prevents dark tunnels/night roads from reading ~10 km/h).
                mm_floor = 0.0
                if mm_patches is not None and self._prev_mm is not None:
                    mm_dys = []
                    for a, b in zip(self._prev_mm, mm_patches):
                        (dx, dy), resp = cv2.phaseCorrelate(a, b, self._mm_hann)
                        # Require forward-dominated scroll so pure camera panning while parked reads 0.
                        if resp >= 0.10 and abs(dx) <= max(2.0, abs(dy) * 1.5):
                            mm_dys.append(float(dy))
                    if mm_dys:
                        dy_avg = max(0.0, float(np.mean(mm_dys)))
                        mm_floor = (dy_avg / (90.0 * dt)) * self.MM_FLOOR_SCALE

                if vo_kmh is not None or mm_floor > 0.0:
                    raw_kmh = vo_kmh if vo_kmh is not None else mm_floor
                    # Only lift with minimap floor when clearly scrolling (>20 km/h) and VO lost texture.
                    if mm_floor >= 20.0 and raw_kmh < mm_floor:
                        raw_kmh = mm_floor

                    # Count consecutive near-zero & decelerating ticks so real stops snap to 0.0
                    # quickly (~0.12 s) instead of tailing off for >1 s, while 1-tick dips stay smooth.
                    if raw_kmh < 2.5:
                        self._zero_ticks += 1
                    else:
                        self._zero_ticks = 0

                    if raw_kmh < self.speed_ema - 2.0:
                        self._low_streak += 1
                    else:
                        self._low_streak = 0

                    if self._zero_ticks >= 2:
                        self.speed_ema = 0.0
                    elif raw_kmh < self.speed_ema:
                        if self._low_streak >= 2:
                            # Sustained braking: open up to fast 0.55 downward response with no floor clip.
                            self.speed_ema = max(0.0, self.speed_ema * 0.45 + raw_kmh * 0.55)
                        else:
                            # Single-frame dip while cruising: stay calm to reject brief texture dropouts.
                            raw_dn = max(raw_kmh, self.speed_ema - 24.0)
                            self.speed_ema = max(0.0, self.speed_ema * 0.72 + raw_dn * 0.28)
                    else:
                        # Accelerating: keep +18 spike guard and smooth 0.22 upward EMA.
                        raw_up = min(raw_kmh, self.speed_ema + 18.0)
                        self.speed_ema = max(0.0, self.speed_ema * 0.78 + raw_up * 0.22)

        self._prev_gray = gray
        self._prev_mm = mm_patches
        self._prev_t = now
        self._prev_frame_ref = frame_rgb
        return self.speed_ema


def is_box_in_cipo_path(box, frame_w, frame_h, corridor, heading_deg=0.0, steer=None, car_yaw=0.0):
    """Return True if vehicle/ped box `(x1, y1, x2, y2)` threatens our planned forward path.

    Shared by live `Perception.step()` and automated regression tests (`test_scenarios.py`) so
    adjacent-lane exclusions, active-turn corner checks, `car_yaw` chase-cam alignment, and the
    near-bumper nose guard stay 1:1.
    """
    x1, y1, x2, y2 = box
    cx_norm = ((x1 + x2) * 0.5) / frame_w
    bottom_center = ((x1 + x2) * 0.5, y2)
    ay = abs(float(car_yaw or 0.0))
    active_turn = (abs(steer or 0.0) >= 0.25) or (abs(heading_deg or 0.0) >= 25.0) or (ay >= 18.0)
    y2_norm = y2 / frame_h
    bw_norm = (x2 - x1) / frame_w

    # Shift medium-range hood centerline toward the car's turned nose when camera lags (|car_yaw|>=12d),
    # while keeping ultra-close bumper range (y>=0.66) protecting both front fenders.
    if ay >= 12.0:
        eff_y = (1.0 if car_yaw >= 0.0 else -1.0) * (ay - 12.0)
        nose_cx = 0.50 + float(np.clip(eff_y / 145.0, -0.18, 0.18))
    else:
        nose_cx = 0.50

    # Ignore vehicles sitting off beside our left/right doors in an adjacent lane
    # (e.g. stopped next to us with clear road straight ahead) unless we're turning into them.
    if y2_norm >= 0.56 and not active_turn:
        if x2 / frame_w < 0.41 or x1 / frame_w > 0.59:
            return False
        if abs(cx_norm - 0.50) > 0.13:
            return False

    # At medium range (0.52..0.625), also ignore cars whose body center is a full lane off-center
    # (|cx-nose_cx| > 0.105) when they stay outside our true hood centerline and we aren't steering
    # into them (eliminates adjacent-lane STOP_HOLD freezes with 0 safety drops).
    side = cx_norm - nose_cx
    steering_toward = (side * (steer or 0.0) > 0.015) or (side * (heading_deg or 0.0) > 1.5)
    crosses_hood = (x2 / frame_w >= (nose_cx - 0.035)) and (x1 / frame_w <= (nose_cx + 0.035))
    if 0.52 <= y2_norm < 0.625 and abs(side) > 0.105 and not steering_toward and not crosses_hood:
        return False

    # During an active turn (|steer|>0.15 or |heading|>20d), a non-close vehicle (y2/h < 0.625)
    # whose entire body stays strictly on the OPPOSITE side of our centerline (`x2 <= nose_cx-0.01`
    # on a right turn, or `x1 >= nose_cx+0.01` on a left turn) cannot block us as we turn away
    # from it, while close bumper threats (y2/h >= 0.625, e.g. 181325 crossing SUV) stay protected.
    turn_sign = 1.0 if ((steer or 0.0) > 0.15 or (heading_deg or 0.0) > 20.0) else (
        -1.0 if ((steer or 0.0) < -0.15 or (heading_deg or 0.0) < -20.0) else 0.0
    )
    if active_turn and turn_sign != 0.0 and y2_norm < 0.625:
        if turn_sign > 0.0 and (x2 / frame_w) <= (nose_cx - 0.01) and cx_norm <= (nose_cx - 0.06):
            return False
        if turn_sign < 0.0 and (x1 / frame_w) >= (nose_cx + 0.01) and cx_norm >= (nose_cx + 0.06):
            return False

    # Test bottom-center; during active turns for genuinely close wide vehicles (y2/h>=0.54,
    # e.g. a parked tow truck blocking a T-junction), also test inner 25% bottom corners so
    # we brake before clipping it without freezing on distant adjacent-lane trucks (y2/h<0.54).
    hit = _point_in_poly(bottom_center, corridor)
    if not hit and active_turn and y2_norm >= 0.54 and bw_norm >= 0.12:
        q_left = (x1 + 0.25 * (x2 - x1), y2)
        q_right = (x1 + 0.75 * (x2 - x1), y2)
        hit = _point_in_poly(q_left, corridor) or _point_in_poly(q_right, corridor)

    # Hard near-bumper nose guard: tracks the car's turned hood `nose_cx` (`0.50` when camera is
    # aligned, shifted toward the car's nose during chase-cam lag) so close bumper threats stay
    # protected while cars beside our rear doors/spoiler at high `|car_yaw|` don't trigger STOP.
    if not hit and y2_norm >= 0.53 and bw_norm >= 0.055:
        if y2_norm >= 0.625:
            if (x2 / frame_w) >= (nose_cx - 0.07) and (x1 / frame_w) <= (nose_cx + 0.07):
                hit = True
        elif crosses_hood:
            hit = True
    return hit


class Perception:
    """YOLO11n FP16 detector + IoU tracker + CIPO lead-vehicle selector."""

    def __init__(self, weights="yolo11n.pt", imgsz=(448, 800), conf=0.27,
                 roi_y=(0.22, 0.88), filter_ego=True):
        """Load YOLO on CUDA (FP16) if available, warm up one dummy pass, and init the tracker."""
        import torch
        from ultralytics import YOLO

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.quantize = "fp16" if self.device != "cpu" else None
        self.imgsz = imgsz
        self.conf = conf
        self.roi_y = roi_y         # vertical (top, bottom) crop band to zoom YOLO onto road/horizon
        self.filter_ego = filter_ego
        self.model = YOLO(weights)
        self.tracker = VehicleTracker()
        self.speed_est = RoadSpeedEstimator()
        self._cue = "CLEAR"
        self._cue_hold = 0         # brief hysteresis frames to prevent CAUTION<->BRAKE chatter

        # Run one warm-up pass so CUDA kernels are compiled before the live 20 Hz loop starts.
        dummy = np.zeros((imgsz[0], imgsz[1], 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=self.imgsz, device=self.device, quantize=self.quantize,
                           classes=ROAD_CLASS_IDS, conf=self.conf, verbose=False)
        dev_name = torch.cuda.get_device_name(0) if self.quantize else "CPU"
        print(f"Perception ready: {weights} on {dev_name} ({'FP16' if self.quantize else 'FP32'}, {imgsz[1]}x{imgsz[0]})")

    def step(self, frame_rgb, heading_deg=0.0, bend_deg=0.0, vp=None, steer=None, car_yaw=0.0):
        """Run detection, tracking, CIPO selection, and braking cue evaluation on one RGB frame."""
        frame_h, frame_w = frame_rgb.shape[:2]
        y_top = round(frame_h * self.roi_y[0])
        y_bot = round(frame_h * self.roi_y[1])
        t0 = time.perf_counter()

        # Crop to the road/horizon band before YOLO so distant cars get ~1.5x more pixels.
        # Ultralytics expects BGR when given a NumPy array.
        bgr = cv2.cvtColor(frame_rgb[y_top:y_bot, :], cv2.COLOR_RGB2BGR)
        res = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            device=self.device,
            quantize=self.quantize,
            classes=ROAD_CLASS_IDS,
            conf=self.conf,
            verbose=False,
        )[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # Extract road-user detections, shift y back to full-frame coords, and exclude our ego car.
        raw_dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, cf, cid in zip(xyxy, confs, clss):
                cls_name = ROAD_CLASSES.get(int(cid))
                if cls_name is None:
                    continue
                b = (int(box[0]), int(box[1]) + y_top, int(box[2]), int(box[3]) + y_top)
                if self.filter_ego and cls_name in VEHICLE_CLASSES.values() and _is_ego_vehicle(b, frame_w, frame_h):
                    continue
                raw_dets.append((cls_name, float(cf), b))

        # Track across frames, estimate km/h via Radial Visual Odometry (masking out vehicles), and check corridor.
        now = time.perf_counter()
        objects = self.tracker.update(raw_dets, now)
        speed = self.speed_est.update(frame_rgb, now, vehicle_boxes=[o.box for o in objects], vp=vp)
        corridor = forward_corridor(
            frame_w, frame_h, heading_deg=heading_deg, bend_deg=bend_deg, steer=steer, car_yaw=car_yaw
        )

        cipo = None
        for obj in objects:
            if obj.conf < CIPO_MIN_CONF:
                continue
            if is_box_in_cipo_path(obj.box, frame_w, frame_h, corridor,
                                   heading_deg=heading_deg, steer=steer, car_yaw=car_yaw):
                obj.in_path = True
                # Closest object has the largest y2 (lowest on screen, nearest our bumper).
                if cipo is None or obj.box[3] > cipo.box[3]:
                    cipo = obj

        # Evaluate lead-vehicle brake lights and compute speed-adaptive longitudinal cue.
        # At higher road-flow speeds, shift BRAKE thresholds earlier to account for ~300 ms latency.
        raw_cue = "CLEAR"
        prox_y, width_frac = 0.0, 0.0
        if cipo is not None:
            cipo.is_cipo = True
            if cipo.cls_name in VEHICLE_CLASSES.values():
                cipo.brake_lights = _detect_brake_lights(frame_rgb, cipo.box)
            prox_y = cipo.box[3] / frame_h
            width_frac = (cipo.box[2] - cipo.box[0]) / frame_w

            # Scale braking thresholds smoothly between city (~20 km/h) and highway (~65+ km/h).
            spd_t = float(np.clip((speed - 20.0) / 45.0, 0.0, 1.0))
            brake_y = BRAKE_PROX_Y - 0.04 * spd_t      # 0.56 slow -> 0.52 fast
            brake_w = BRAKE_WIDTH - 0.025 * spd_t      # 0.105 slow -> 0.080 fast
            # Only trust monocular TTC once the box is large enough that 1-px jitter won't fake impact.
            valid_ttc = cipo.ttc_s if width_frac >= TTC_MIN_WIDTH else None

            if ((prox_y >= brake_y and width_frac >= BRAKE_MIN_WIDTH)
                    or (width_frac >= brake_w and prox_y >= 0.54)
                    or (valid_ttc is not None and valid_ttc <= BRAKE_TTC_S)):
                raw_cue = "BRAKE"
            elif ((prox_y >= CAUTION_PROX_Y and width_frac >= CAUTION_MIN_WIDTH)
                  or width_frac >= CAUTION_WIDTH
                  or cipo.brake_lights
                  or (valid_ttc is not None and valid_ttc <= CAUTION_TTC_S)):
                raw_cue = "CAUTION"

        # Hysteresis: escalate immediately (CLEAR -> CAUTION -> BRAKE), hold 3 frames before relaxing.
        rank = {"CLEAR": 0, "CAUTION": 1, "BRAKE": 2}
        if rank[raw_cue] >= rank[self._cue]:
            self._cue = raw_cue
            self._cue_hold = 3 if raw_cue != "CLEAR" else 0
        elif self._cue_hold > 0:
            self._cue_hold -= 1
        else:
            self._cue = raw_cue

        return PerceptionResult(
            objects=objects,
            cipo=cipo,
            corridor=corridor,
            cue=self._cue,
            infer_ms=infer_ms,
            speed=speed,
            cipo_prox_y=prox_y,
            cipo_width=width_frac,
        )
