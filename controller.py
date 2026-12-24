"""
controller.py - Milestone 4: Rule-based lateral + longitudinal FSD driving controller.

Combines three perception streams into smooth, latency-safe virtual controller commands:
  1. Route guidance (`RouteInfo` from minimap GPS)      -> where to turn and when to stop
  2. Road & lane segmentation (`RoadResult` from YOLOP) -> lane centering and drivable space
  3. Vehicle tracking & CIPO (`PerceptionResult`)       -> collision avoidance and road speed

Longitudinal state machine:
  - CRUISE    : open road; follows sightline- and curve-capped target speed
  - FOLLOW    : lead vehicle in corridor (`CAUTION`); matches slower pace & watches brake lights
  - STOP_HOLD : lead vehicle close (`BRAKE`); brakes to a stop, then releases L2 so GTA won't reverse
  - CREEP     : low-speed advance during arrival, sharp turns, or cautious resume after a stop
  - NUDGE     : cautious in-lane go-around when stopped >= 3s behind a stationary blocker with
                verified clear drivable asphalt beside it

Tuned conservatively for ~300 ms PS5 streaming latency using steering slew-rate limiting and
speed caps so closed-loop driving stays smooth without pilot-induced oscillation.
"""
from dataclasses import dataclass
import threading
import time

import numpy as np


@dataclass(frozen=True)
class DriveProfile:
    """Tuning preset controlling speed ceilings, throttle authority, and steering smoothness."""
    name: str
    cruise_speed: float       # target road-flow speed index on straight open road
    follow_speed: float       # target road-flow speed index when following a lead vehicle
    creep_speed: float        # target road-flow speed index during sharp turns / arrival / resume
    max_throttle: float       # upper R2 gas cap (0..1) so brief flow-speed dips never floor throttle
    max_steer: float          # maximum left-stick steering magnitude (0..1)
    steer_slew: float         # max steering change per 20 Hz tick (prevents 300 ms lag oscillation)
    allow_nudge: bool = True  # whether to allow cautious go-around around stationary blockers


# Latency-safe city-to-arterial profiles calibrated in ~km/h for ~300 ms PS5 streaming lag.
PROFILES = {
    "chill": DriveProfile(
        name="chill",
        cruise_speed=40.0,
        follow_speed=28.0,
        creep_speed=18.0,
        max_throttle=0.45,
        max_steer=0.70,
        steer_slew=0.14,
        allow_nudge=True,
    ),
    "standard": DriveProfile(
        name="standard",
        cruise_speed=55.0,
        follow_speed=38.0,
        creep_speed=22.0,
        max_throttle=0.52,
        max_steer=0.64,
        steer_slew=0.14,
        allow_nudge=True,
    ),
}


@dataclass
class DriveCommand:
    """Planned output of one 20 Hz controller tick (shown in manual shadow mode & sent when engaged)."""
    state: str                       # CRUISE | FOLLOW | STOP_HOLD | CREEP | NUDGE_L | NUDGE_R | ARRIVED | HOLD
    steer: float = 0.0               # smoothed virtual left stick X (-1 left .. +1 right)
    throttle: float = 0.0            # virtual R2 gas (0..1)
    brake: float = 0.0               # virtual L2 brake (0..1)
    target_speed: float = 0.0        # sightline-adjusted target flow speed index
    reason: str = ""                 # short human-readable explanation for Drive debug / HUD
    release_reason: str | None = None  # non-None when controller requests safe automatic disengage


def play_chime(kind="engage"):
    """Play a non-blocking Tesla-style audio cue on Windows (0 ms impact on the 20 Hz loop)."""
    def _beep():
        try:
            import winsound
            tones = [(880, 70), (1175, 85)] if kind == "engage" else [(660, 80), (440, 110)]
            for freq, dur in tones:
                winsound.Beep(freq, dur)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


def _find_passable_gap(road, perception, frame_w, frame_h):
    """Find contiguous car-width green drivable asphalt gaps to the left/right of a blocking CIPO.

    Subtracts every detected YOLO vehicle/pedestrian box (with ±3% safety margin) from YOLOP's
    green drivable mask, explicitly vetoes any side with a non-CIPO car right beside our ego car,
    and returns `(left_fit_w, left_cx, right_fit_w, right_cx)` where `*_fit_w` is the widest
    contiguous free green span in normalized frame width [0..1] and `*_cx` is its center X [0..1].
    """
    if road is None or road.drivable_mask is None or frame_w <= 0 or frame_h <= 0:
        return 0.0, 0.5, 0.0, 0.5

    da = road.drivable_mask
    mh, mw = da.shape[:2]
    free = (da > 0).astype(np.uint8)
    # Exclude the bottom-left minimap box from free drivable space.
    free[int(mh * 0.78):, :int(mw * 0.23)] = 0

    left_veto = False
    right_veto = False
    cipo_x1_m = int(mw * 0.42)
    cipo_x2_m = int(mw * 0.58)
    pad_x = max(2, int(mw * 0.03))

    if perception is not None:
        for obj in perception.objects:
            x1, y1, x2, y2 = obj.box
            mx1 = max(0, int(x1 / frame_w * mw) - pad_x)
            mx2 = min(mw, int(x2 / frame_w * mw) + pad_x)
            my1 = max(0, int(y1 / frame_h * mh))
            my2 = min(mh, int(y2 / frame_h * mh))
            free[my1:my2, mx1:mx2] = 0

            if obj.is_cipo:
                cipo_x1_m = mx1
                cipo_x2_m = mx2
                continue

            # Veto a side if any adjacent vehicle/person is right beside us on that side.
            cx = 0.5 * (x1 + x2) / frame_w
            bot = y2 / frame_h
            if bot >= 0.46:
                if (x1 / frame_w) <= 0.46 and (x2 / frame_w) >= 0.04 and cx <= 0.48:
                    left_veto = True
                if (x2 / frame_w) >= 0.54 and (x1 / frame_w) <= 0.96 and cx >= 0.52:
                    right_veto = True

    # Inspect column-wise free drivable road in the pass-around band (y=0.56..0.78).
    band = free[int(mh * 0.56):int(mh * 0.78), :]
    col_free = np.mean(band > 0, axis=0) >= 0.35

    def _widest_span(start_x, end_x):
        if end_x <= start_x:
            return 0.0, 0.5
        best_len, best_cx = 0, 0.5
        cur = 0
        for x in range(start_x, end_x):
            if col_free[x]:
                cur += 1
                if cur > best_len:
                    best_len = cur
                    best_cx = (x - 0.5 * cur + 0.5) / mw
            else:
                cur = 0
        return best_len / mw, best_cx

    lw, lcx = (0.0, 0.5) if left_veto else _widest_span(int(mw * 0.04), cipo_x1_m)
    rw, rcx = (0.0, 0.5) if right_veto else _widest_span(cipo_x2_m, int(mw * 0.96))
    return lw, lcx, rw, rcx


class DrivingController:
    """Stateful 20 Hz rule-based FSD planner combining GPS, YOLOP lanes, and YOLO CIPO cues."""

    # Timing and GTA-specific thresholds (speeds in ~km/h from snappy Radial Visual Odometry).
    STOP_SPEED_THRESH = 3.5      # release L2 once nearly stopped so GTA never shifts into reverse
    MAX_BRAKE_PULSE_S = 0.85     # max continuous L2 hold once slow (<12 km/h) to avoid reverse
    CLEAR_RESUME_S = 0.40        # seconds CIPO must stay non-BRAKE before leaving STOP_HOLD
    CREEP_RESUME_S = 1.20        # seconds to ease forward in CREEP after a full stop
    NUDGE_WAIT_S = 1.20          # seconds stopped/slow behind a blocker before checking car-fit green gap
    NUDGE_MAX_S = 4.50           # safety timeout on an active go-around nudge
    NUDGE_FIT_WIDTH = 0.24       # min contiguous green-mask width (fraction of frame) for our car to fit
    NUDGE_ABORT_WIDTH = 0.15     # abort go-around if green gap narrows below this or a side car appears
    NUDGE_MAX_CIPO_Y = 0.61      # don't push forward into a bumper-to-bumper car (y>=0.62 has no swing room)
    ARRIVED_HOLD_S = 0.80        # brake-to-stop duration before auto-releasing at waypoint
    UTURN_DEBOUNCE_TICKS = 3     # consecutive UTURN ticks required to ignore 1-frame bridge/water glitches
    STUCK_TIMEOUT_S = 3.50       # cut throttle & disengage if wedged at ~0 km/h under high gas

    def __init__(self, profile="chill", allow_nudge=True):
        """Initialize the driving profile and internal state timers."""
        base = PROFILES.get(profile, PROFILES["chill"])
        self.profile = DriveProfile(
            name=base.name,
            cruise_speed=base.cruise_speed,
            follow_speed=base.follow_speed,
            creep_speed=base.creep_speed,
            max_throttle=base.max_throttle,
            max_steer=base.max_steer,
            steer_slew=base.steer_slew,
            allow_nudge=base.allow_nudge and allow_nudge,
        )
        self.reset()

    def reset(self):
        """Clear longitudinal timers and steering smoothing (call on engage/disengage)."""
        self.state = "CRUISE"
        self._last_steer = 0.0
        self._prev_raw_steer: float | None = None
        self._d_steer_ema = 0.0
        self._target_speed_cmd: float | None = None
        self._low_da_ticks = 0
        self._uturn_ticks = 0
        self._brake_start_t: float | None = None
        self._brake_entry_speed: float = 0.0
        self._stop_enter_t: float | None = None
        self._clear_since_t: float | None = None
        self._creep_until_t: float = 0.0
        self._slow_follow_since_t: float | None = None
        self._nudge_dir: int = 0          # -1 = left, +1 = right, 0 = none
        self._nudge_gap_cx: float = 0.5   # normalized X center of active passable green asphalt gap
        self._nudge_start_t: float | None = None
        self._nudge_stuck_t: float | None = None
        self._arrived_since_t: float | None = None
        self._stuck_since_t: float | None = None
        self._has_moved: bool = False

    def _ramp_target_speed(self, desired):
        """Slew-limit non-emergency target speed changes (fast lift off gas entering turns)."""
        if self._target_speed_cmd is None:
            self._target_speed_cmd = desired
            return desired
        step = float(np.clip(desired - self._target_speed_cmd, -3.5, 1.5))
        self._target_speed_cmd = max(0.0, self._target_speed_cmd + step)
        return self._target_speed_cmd

    def _smooth_steer(self, raw_steer, speed, abs_heading=0.0, turn_severity=0.0):
        """Two-regime steering filter: calm lane-keeping ceiling + crisp intersection-turn lock.

        - Lane regime (|h| <= 26 deg & turn_severity < 42 deg): tight ceiling (0.38 <=22 km/h,
          0.28 at 40, 0.22 at 55, 0.15 at 80+) and gentle slew (0.09 -> 0.05) so lane changes
          and curved bridges never swing wall-to-wall.
        - Turn regime (blends in smoothly over |h|=26..42 deg or turn_severity=42..56 deg):
          unlocks crisp city turn lock (up to max_steer, 0.50 at 40, 0.44 at 55, 0.30 at 80).
        - Asymmetric unwind damping (1.8x when steering shrinks toward 0, 0.8x when turning in)
          releases steering early for ~300 ms PS5 lag so turns land in the right lane without
          oversteering into oncoming traffic.
        """
        if self._prev_raw_steer is None:
            self._prev_raw_steer = raw_steer
            self._d_steer_ema = 0.0
        else:
            d_raw = raw_steer - self._prev_raw_steer
            self._d_steer_ema = self._d_steer_ema * 0.58 + d_raw * 0.42
            self._prev_raw_steer = raw_steer
        unwinding = (self._d_steer_ema * raw_steer) < 0.0
        d_gain = 1.8 if unwinding else 0.8
        d_term = float(np.clip(self._d_steer_ema * d_gain, -0.18, 0.18))
        damped = raw_steer + d_term

        # Blend cleanly between calm lane-keeping cap and decisive low-speed intersection lock.
        lane_lim = float(np.interp(speed, [22.0, 40.0, 55.0, 80.0], [0.38, 0.28, 0.22, 0.15]))
        turn_lim = float(np.interp(speed, [20.0, 34.0, 50.0, 80.0],
                                   [self.profile.max_steer, min(self.profile.max_steer, 0.64), 0.48, 0.30]))
        blend_h = float(np.clip((abs_heading - 25.0) / 15.0, 0.0, 1.0))
        blend_s = float(np.clip((turn_severity - 34.0) / 14.0, 0.0, 1.0))
        turn_blend = max(blend_h, blend_s)
        limit = lane_lim + (turn_lim - lane_lim) * turn_blend

        lane_slew = float(np.interp(speed, [25.0, 55.0, 85.0], [0.09, 0.07, 0.05]))
        turn_slew = float(np.interp(speed, [25.0, 55.0, 85.0],
                                    [self.profile.steer_slew, min(self.profile.steer_slew, 0.11), 0.08]))
        slew = lane_slew + (turn_slew - lane_slew) * turn_blend

        target = float(np.clip(damped, -limit, limit))
        delta = float(np.clip(target - self._last_steer, -slew, slew))
        self._last_steer = float(np.clip(self._last_steer + delta, -limit, limit))
        return self._last_steer

    def _speed_control(self, speed, target_speed, hard_brake=False, allow_trim_brake=False, now=None):
        """Convert (current flow speed, target speed) into fluid (throttle, brake) commands.

        - Feathers throttle smoothly around target_speed (light ~0.20 holding gas at err=0)
          instead of dropping off a cliff to 0.0, preventing gas-coast-brake yo-yoing.
        - Coasts naturally to shed speed during normal cruising; only applies light trim braking
          when `allow_trim_brake=True` (sharp turn or braking lead car) and well over target.
        - GTA-specific anti-reverse rule: releases L2 once speed drops below STOP_SPEED_THRESH
          OR after MAX_BRAKE_PULSE_S of continuous braking (accounting for ~300 ms stream lag
          so L2 is never still held after the car has already stopped on PS5).
        """
        t = time.perf_counter() if now is None else now
        if hard_brake or target_speed <= 0.1:
            if speed <= self.STOP_SPEED_THRESH:
                self._brake_start_t = None
                return 0.0, 0.0
            if self._brake_start_t is None:
                self._brake_start_t = t
                self._brake_entry_speed = speed
            # Scale L2 pulse duration and strength by entry speed: from SPD 5-12 a crisp ~0.18-0.25s
            # tap stops a creep dead without reversing; never cut braking early while still >=12 km/h!
            spd_frac = float(np.clip((self._brake_entry_speed - self.STOP_SPEED_THRESH) / 36.0, 0.0, 1.0))
            max_hold_s = 0.16 + (self.MAX_BRAKE_PULSE_S - 0.16) * spd_frac
            if (t - self._brake_start_t) >= max_hold_s and speed < 12.0:
                # Car is nearly stopped on PS5; coast instead of shifting into reverse.
                return 0.0, 0.0
            peak_brk = 0.75 if hard_brake else 0.55
            brk = float(np.clip(0.32 + (peak_brk - 0.32) * spd_frac, 0.32, peak_brk))
            return 0.0, brk
        self._brake_start_t = None

        err = target_speed - speed
        if err > -10.0:
            # Smooth feathered throttle: launches cleanly, holds ~0.20 at target, fades to 0 by +10 over.
            throttle = float(np.clip(0.20 + err * 0.016, 0.0, self.profile.max_throttle))
            return throttle, 0.0
        if allow_trim_brake and err < -14.0 and speed > self.STOP_SPEED_THRESH:
            # Gentle braking only when approaching a sharp corner or braking lead way too fast.
            brake = float(np.clip((-err - 14.0) * 0.015, 0.10, 0.28))
            return 0.0, brake
        # Natural coasting: lift off gas and let engine drag shed speed smoothly.
        return 0.0, 0.0

    def step(self, route_info, perception, road=None, frame_shape=None,
             in_gameplay=True, now=None, check_stuck=True, allow_no_gps=False):
        """Compute one 20 Hz DriveCommand from current GPS, YOLO, and YOLOP perception outputs."""
        t = time.perf_counter() if now is None else now
        speed = perception.speed if perception is not None else 0.0
        cue = perception.cue if perception is not None else "CLEAR"
        cipo = perception.cipo if perception is not None else None
        frame_h, frame_w = frame_shape[:2] if frame_shape is not None else (0, 0)

        # 1. Safety & route-termination checks (always take top priority).
        if not in_gameplay:
            self._last_steer = 0.0
            return DriveCommand(state="HOLD", reason="paused/menu", release_reason="game paused / menu")

        if route_info is None or route_info.state == "LOST":
            if not allow_no_gps:
                self._last_steer = 0.0
                return DriveCommand(state="HOLD", reason="route lost", release_reason="GPS route lost")
            heading, bend = 0.0, 0.0
            self._uturn_ticks = 0
            self._arrived_since_t = None
        else:
            if route_info.state == "UTURN":
                # Debounce UTURN for 3 ticks (~0.15 s) so a 1-frame turquoise water or icon glitch
                # under an overpass never kills a run, while real missed turns still disengage cleanly.
                self._uturn_ticks += 1
                if self._uturn_ticks >= self.UTURN_DEBOUNCE_TICKS:
                    self._last_steer = 0.0
                    return DriveCommand(state="HOLD", reason="U-turn needed",
                                        release_reason="GPS route behind car (U-turn needed)")
                return DriveCommand(state=self.state, steer=self._last_steer * 0.5,
                                    throttle=0.0, brake=0.0, target_speed=0.0,
                                    reason="UTURN check")
            self._uturn_ticks = 0

            if route_info.state == "ARRIVED":
                # Pull cleanly to a stop at the waypoint, then release without reversing.
                if self._arrived_since_t is None:
                    self._arrived_since_t = t
                throttle, brake = self._speed_control(speed, 0.0, hard_brake=False, now=t)
                done = speed <= self.STOP_SPEED_THRESH or (t - self._arrived_since_t) >= self.ARRIVED_HOLD_S
                return DriveCommand(
                    state="ARRIVED",
                    steer=self._smooth_steer(0.0, speed),
                    throttle=throttle,
                    brake=brake,
                    target_speed=0.0,
                    reason="waypoint reached",
                    release_reason="waypoint reached" if done else None,
                )
            self._arrived_since_t = None

            if route_info.target is None or route_info.heading is None:
                if not allow_no_gps:
                    self._last_steer = 0.0
                    return DriveCommand(state="HOLD", reason="no GPS target", release_reason="GPS route lost")
                heading, bend = 0.0, 0.0
            else:
                heading = route_info.heading
                bend = route_info.bend

        # 2. Lateral steering base: prefer YOLOP+GPS fused planned_steer, else pure-pursuit GPS.
        same_sign_bend = (heading * bend) > 0.0
        # Combine same-sign heading + bend so 90-deg turns lift off gas smoothly instead of
        # accelerating mid-intersection when near/far angles split 50/50.
        if same_sign_bend:
            turn_severity = max(abs(heading), abs(bend), abs(heading) + 0.60 * abs(bend))
        else:
            turn_severity = max(abs(heading), abs(bend))
        if road is not None:
            # Use YOLOP+GPS fused planned_steer directly (disable refine_steer_on_mask override,
            # which pulled turns/straights toward bright green patches under shadows & overpasses).
            raw_steer = road.planned_steer
        else:
            # GPS-only lateral mode (--no-lanes): anticipate sharp junctions (|bend| >= 28 deg).
            eff_h = heading + (0.30 * bend if abs(bend) >= 28.0 else 0.0)
            raw_steer = float(np.clip(eff_h * 0.015, -self.profile.max_steer, self.profile.max_steer))

        # 3. Sightline-aware curve speed cap (slows ahead of bends to leave margin for ~300 ms lag).
        # Tight 90-deg intersections (>=52 deg) cap at ~16 km/h so the car stays inside the turn arc.
        if turn_severity >= 52.0:
            curve_cap = min(self.profile.creep_speed, 16.0)
        elif turn_severity >= 40.0:
            curve_cap = self.profile.creep_speed
        elif turn_severity >= 22.0:
            # Linearly interpolate between cruise_speed (22 deg) and creep_speed (40 deg).
            frac = (turn_severity - 22.0) / 18.0
            curve_cap = self.profile.cruise_speed * (1.0 - frac) + self.profile.creep_speed * frac
        else:
            curve_cap = self.profile.cruise_speed

        # Guardrail: drop to creep only after 0.5s (10 ticks) where BOTH asphalt and lanes vanish.
        if road is not None and road.drivable_ratio < 0.08 and road.lane_offset is None:
            self._low_da_ticks += 1
        else:
            self._low_da_ticks = 0
        low_drivable = self._low_da_ticks >= 10

        # 4. Longitudinal state transitions: STOP_HOLD <-> NUDGE <-> CREEP / FOLLOW / CRUISE.
        def _pick_nudge_side(lw, lcx, rw, rcx):
            """Choose left or right car-fit green asphalt gap, preferring GPS direction or right side."""
            l_ok = lw >= self.NUDGE_FIT_WIDTH
            r_ok = rw >= self.NUDGE_FIT_WIDTH
            if l_ok and r_ok:
                # Follow GPS turn direction if turning; else prefer right side to avoid oncoming lanes.
                if heading <= -10.0:
                    return -1, lcx
                return 1, rcx
            if r_ok:
                return 1, rcx
            if l_ok:
                return -1, lcx
            return 0, 0.5

        if self.state in ("NUDGE_L", "NUDGE_R"):
            # Maintain go-around until corridor clears for 0.4s, or abort immediately if gap closes,
            # car gets bumper-to-bumper (y > NUDGE_MAX_CIPO_Y + 0.03), or wheels stall against bumper.
            lw, lcx, rw, rcx = _find_passable_gap(road, perception, frame_w, frame_h)
            side_w = lw if self._nudge_dir < 0 else rw
            side_cx = lcx if self._nudge_dir < 0 else rcx
            nudge_elapsed = 0.0 if self._nudge_start_t is None else (t - self._nudge_start_t)
            cipo_y_norm = (cipo.box[3] / frame_h) if (cipo is not None and frame_h > 0) else 0.0
            if speed < 1.5 and nudge_elapsed > 0.6:
                if self._nudge_stuck_t is None:
                    self._nudge_stuck_t = t
            else:
                self._nudge_stuck_t = None
            stuck_too_long = self._nudge_stuck_t is not None and (t - self._nudge_stuck_t) >= 0.8

            if cue == "CLEAR":
                if self._clear_since_t is None:
                    self._clear_since_t = t
                if (t - self._clear_since_t) >= self.CLEAR_RESUME_S:
                    self.state = "CREEP"
                    self._nudge_dir = 0
                    self._nudge_stuck_t = None
                    self._creep_until_t = t + self.CREEP_RESUME_S
            else:
                self._clear_since_t = None
                if (side_w < self.NUDGE_ABORT_WIDTH or nudge_elapsed >= self.NUDGE_MAX_S
                        or cipo_y_norm > self.NUDGE_MAX_CIPO_Y + 0.03 or stuck_too_long):
                    # Gap narrowed, too close to swing out, or stalled against bumper -> STOP_HOLD.
                    self.state = "STOP_HOLD"
                    self._nudge_dir = 0
                    self._nudge_stuck_t = None
                    self._stop_enter_t = t
                else:
                    self._nudge_gap_cx = side_cx

        elif cue == "BRAKE":
            # Immediate perception veto: a vehicle or pedestrian is closely blocking our path.
            if self.state != "STOP_HOLD":
                self.state = "STOP_HOLD"
                self._stop_enter_t = t
            self._clear_since_t = None
            self._slow_follow_since_t = None

            # If stopped behind a stationary blocker WITH enough forward swing clearance
            # (cipo_y <= NUDGE_MAX_CIPO_Y, not nose-to-tail!), move around into a car-fit green gap.
            stopped_dur = 0.0 if self._stop_enter_t is None else (t - self._stop_enter_t)
            cipo_y_norm = (cipo.box[3] / frame_h) if (cipo is not None and frame_h > 0) else 1.0
            if (self.profile.allow_nudge and cipo is not None
                    and cipo_y_norm <= self.NUDGE_MAX_CIPO_Y
                    and speed <= self.STOP_SPEED_THRESH and stopped_dur >= self.NUDGE_WAIT_S):
                lw, lcx, rw, rcx = _find_passable_gap(road, perception, frame_w, frame_h)
                ndir, ncx = _pick_nudge_side(lw, lcx, rw, rcx)
                if ndir != 0:
                    self._nudge_dir = ndir
                    self._nudge_gap_cx = ncx
                    self._nudge_start_t = t
                    self._nudge_stuck_t = None
                    self.state = "NUDGE_L" if ndir < 0 else "NUDGE_R"

        elif self.state == "STOP_HOLD":
            # Require a brief clear window before rolling again to prevent stop/go stutter.
            if self._clear_since_t is None:
                self._clear_since_t = t
            if (t - self._clear_since_t) >= self.CLEAR_RESUME_S:
                self.state = "CREEP"
                self._stop_enter_t = None
                self._creep_until_t = t + self.CREEP_RESUME_S

        else:
            # Active rolling states: choose between FOLLOW (+ rolling go-around), CREEP, and CRUISE.
            self._stop_enter_t = None
            self._clear_since_t = None
            if cue == "CAUTION":
                self.state = "FOLLOW"
                # If stuck rolling slowly behind a close blocker with a car-fit green lane beside it,
                # flow smoothly around it without needing to come to a dead stop first.
                cipo_close = (cipo is not None and frame_h > 0 and (cipo.box[3] / frame_h) >= 0.52)
                if self.profile.allow_nudge and cipo_close and speed <= 20.0 and abs(heading) < 25.0:
                    if self._slow_follow_since_t is None:
                        self._slow_follow_since_t = t
                    elif (t - self._slow_follow_since_t) >= self.NUDGE_WAIT_S:
                        lw, lcx, rw, rcx = _find_passable_gap(road, perception, frame_w, frame_h)
                        ndir, ncx = _pick_nudge_side(lw, lcx, rw, rcx)
                        if ndir != 0:
                            self._nudge_dir = ndir
                            self._nudge_gap_cx = ncx
                            self._nudge_start_t = t
                            self._slow_follow_since_t = None
                            self.state = "NUDGE_L" if ndir < 0 else "NUDGE_R"
                else:
                    self._slow_follow_since_t = None
            else:
                self._slow_follow_since_t = None
                if (route_info.state == "ARRIVING" or turn_severity >= 35.0
                        or low_drivable or t < self._creep_until_t):
                    self.state = "CREEP"
                else:
                    self.state = "CRUISE"

        # 5. Compute final (steer, throttle, brake) for the active state.
        abs_h = abs(heading)
        if self.state == "STOP_HOLD":
            target_speed = 0.0
            self._target_speed_cmd = 0.0
            throttle, brake = self._speed_control(speed, 0.0, hard_brake=True, now=t)
            steer = self._smooth_steer(raw_steer * 0.5, speed, abs_heading=abs_h, turn_severity=turn_severity)
            reason = "lead close (hold)" if brake == 0.0 else "braking for lead"

        elif self.state in ("NUDGE_L", "NUDGE_R"):
            target_speed = self._ramp_target_speed(self.profile.creep_speed * 0.70)
            throttle, brake = self._speed_control(speed, target_speed)
            throttle = min(throttle, 0.32)  # gentle pull-out gas so we never lunge into a bumper
            # Commit decisively toward the passable green gap center (minimum +-0.38 lock so
            # we actually clear the blocker's corner instead of grazing straight into its tail).
            gap_mag = float(np.clip(abs(self._nudge_gap_cx - 0.5) * 1.45, 0.38, 0.48))
            nudge_steer = self._nudge_dir * gap_mag
            steer = self._smooth_steer(nudge_steer, speed, abs_heading=max(abs_h, 38.0), turn_severity=max(turn_severity, 50.0))
            reason = "go-around left" if self._nudge_dir < 0 else "go-around right"

        elif self.state == "FOLLOW":
            # Tighten pace if the lead car's brake lights are on or TTC is tightening.
            closing_fast = cipo is not None and (
                cipo.brake_lights or (cipo.ttc_s is not None and cipo.ttc_s < 3.2)
            )
            base_follow = self.profile.creep_speed if closing_fast else self.profile.follow_speed
            target_speed = self._ramp_target_speed(min(curve_cap, base_follow))
            throttle, brake = self._speed_control(speed, target_speed, allow_trim_brake=closing_fast)
            steer = self._smooth_steer(raw_steer, speed, abs_heading=abs_h, turn_severity=turn_severity)
            reason = "lead braking" if closing_fast else "following lead"

        elif self.state == "CREEP":
            target_speed = self._ramp_target_speed(min(curve_cap, self.profile.creep_speed))
            throttle, brake = self._speed_control(speed, target_speed,
                                                  allow_trim_brake=(turn_severity >= 35.0))
            steer = self._smooth_steer(raw_steer, speed, abs_heading=abs_h, turn_severity=turn_severity)
            if route_info.state == "ARRIVING":
                reason = "arriving"
            elif turn_severity >= 35.0:
                reason = f"sharp turn {turn_severity:.0f}d"
            elif low_drivable:
                reason = "low drivable area"
            else:
                reason = "resuming from stop"

        else:  # CRUISE
            target_speed = self._ramp_target_speed(curve_cap)
            throttle, brake = self._speed_control(speed, target_speed)
            steer = self._smooth_steer(raw_steer, speed, abs_heading=abs_h, turn_severity=turn_severity)
            reason = "open road" if curve_cap >= self.profile.cruise_speed - 1.0 else "curving"

        # 6. Stuck / wedged cutoff: once the car has actually moved (prevents false triggers while
        # launching from standstill), cut gas & disengage safely if pinned at ~0 km/h under high gas.
        if speed >= 4.0:
            self._has_moved = True
        if check_stuck and self._has_moved and self.state in ("CRUISE", "CREEP", "FOLLOW") and throttle >= 0.30 and speed < 1.5:
            if self._stuck_since_t is None:
                self._stuck_since_t = t
            elif (t - self._stuck_since_t) >= self.STUCK_TIMEOUT_S:
                self._stuck_since_t = None
                self._last_steer = 0.0
                return DriveCommand(
                    state="HOLD", steer=0.0, throttle=0.0, brake=0.0, target_speed=0.0,
                    reason="stuck / wedged", release_reason="vehicle stuck (0 km/h under throttle)",
                )
        else:
            self._stuck_since_t = None

        return DriveCommand(
            state=self.state,
            steer=steer,
            throttle=throttle,
            brake=brake,
            target_speed=target_speed,
            reason=reason,
        )
