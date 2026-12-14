"""
override.py - Milestone 3: Instant DualSense takeover override, shadow-mode metrics, and disengagement clips.

Gives the driver Tesla-style immediate takeover:
  - Pulling physical L2 (brake) or deflecting the left stick past a deadzone disengages immediately.
  - Pressing physical R2 (throttle) can gently nudge speed without disengaging.
  - A rolling RAM ring buffer saves the last ~5 seconds around any manual takeover to
    data/disengagements/ for debugging and future correction training.
  - ShadowModeLogger compares live AI decisions against human driving in manual mode.
"""
from collections import deque
import csv
from datetime import datetime
import os
import queue
import threading
import time

# Allow SDL/pygame to read the DualSense while chiaki-ng has Windows focus.
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import cv2
import numpy as np


AXIS_STEER, AXIS_BRAKE, AXIS_THROTTLE = 0, 4, 5  # DualSense left stick X, L2, R2
STEER_OVERRIDE_DEADZONE = 0.25                   # stick deflection that triggers immediate disengage
BRAKE_OVERRIDE_THRESH = 0.15                     # L2 pull (0..1) that triggers immediate disengage
THROTTLE_NUDGE_THRESH = 0.10                     # R2 pull (0..1) for optional speed nudge


def _norm_trigger(raw):
    """Convert an SDL trigger axis from [-1..+1] (rest..pressed) to [0..1]."""
    return float(np.clip((raw + 1.0) * 0.5, 0.0, 1.0))


class DualSenseMonitor:
    """Non-blocking physical DualSense reader for instant override and shadow-mode comparison.

    Degrades gracefully (available=False) if no physical controller is connected, so
    keyboard-only testing continues working without errors.
    """

    def __init__(self, joy_index=0):
        """Open the physical controller via pygame if available."""
        self.available = False
        self._pygame = None
        self._js = None
        self._triggers_warmed = False
        try:
            import pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() > joy_index:
                js = pygame.joystick.Joystick(joy_index)
                js.init()
                self._pygame = pygame
                self._js = js
                self.available = True
                print(f"DualSense override ready: {js.get_name()}")
        except Exception as e:
            print(f"DualSense monitor unavailable ({e}); hotkey-only override active")

    def read(self):
        """Poll SDL and return (steer -1..1, throttle 0..1, brake 0..1), or None if unavailable."""
        if not self.available:
            return None
        self._pygame.event.pump()
        steer = float(self._js.get_axis(AXIS_STEER))
        raw_thr = float(self._js.get_axis(AXIS_THROTTLE))
        raw_brk = float(self._js.get_axis(AXIS_BRAKE))
        # SDL reports untouched triggers as exact 0.0 (which normalizes to 0.5) until moved once.
        if not self._triggers_warmed:
            if raw_thr != 0.0 or raw_brk != 0.0:
                self._triggers_warmed = True
            else:
                return steer, 0.0, 0.0
        return steer, _norm_trigger(raw_thr), _norm_trigger(raw_brk)

    def check_override(self):
        """Return 'brake' or 'steer' if the driver is physically taking over, else None."""
        ctrl = self.read()
        if ctrl is None:
            return None
        steer, _, brake = ctrl
        if brake >= BRAKE_OVERRIDE_THRESH:
            return "brake"
        if abs(steer) >= STEER_OVERRIDE_DEADZONE:
            return "steer"
        return None

    def throttle_nudge(self):
        """Return physical R2 throttle (0..1) if pressed past deadzone, else 0.0."""
        ctrl = self.read()
        if ctrl is None:
            return 0.0
        return ctrl[1] if ctrl[1] >= THROTTLE_NUDGE_THRESH else 0.0


class ShadowRecorder:
    """Tracks live shadow-mode metrics and buffers a rolling 5-second clip for manual takeovers."""

    def __init__(self, buffer_frames=100,
                 out_root=os.path.join("data", "recordings", "disengagements")):
        """Initialize the rolling RAM ring buffer (~5 s at 20 Hz) and shadow-mode counters."""
        self.out_root = out_root
        self.ring = deque(maxlen=buffer_frames)
        self.ticks = 0
        self.steer_abs_err_sum = 0.0
        self.steer_samples = 0
        self.phantom_brakes = 0
        self.brake_ticks = 0

    def push(self, canvas_bgr, human_ctrl=None, ai_steer=None, ai_cue="CLEAR",
             speed=0.0, lane_offset=None):
        """Record one tick into the rolling ring buffer and update shadow-mode agreement stats."""
        now = time.perf_counter()
        self.ticks += 1
        h_steer = human_ctrl[0] if human_ctrl is not None else None
        h_thr = human_ctrl[1] if human_ctrl is not None else None
        h_brk = human_ctrl[2] if human_ctrl is not None else None

        # Shadow-mode comparison while human is driving manually.
        if h_steer is not None and ai_steer is not None:
            self.steer_abs_err_sum += abs(h_steer - ai_steer)
            self.steer_samples += 1
        if ai_cue == "BRAKE":
            self.brake_ticks += 1
            # Count a likely phantom brake if AI commands BRAKE while human is accelerating with no brake.
            if h_thr is not None and h_brk is not None and h_thr > 0.25 and h_brk < 0.05:
                self.phantom_brakes += 1

        self.ring.append((
            now,
            canvas_bgr.copy(),
            {
                "t": f"{now:.3f}",
                "human_steer": "" if h_steer is None else f"{h_steer:.3f}",
                "human_thr": "" if h_thr is None else f"{h_thr:.3f}",
                "human_brk": "" if h_brk is None else f"{h_brk:.3f}",
                "ai_steer": "" if ai_steer is None else f"{ai_steer:.3f}",
                "ai_cue": ai_cue,
                "speed": f"{speed:.1f}",
                "lane_offset": "" if lane_offset is None else f"{lane_offset:.3f}",
            },
        ))

    def save_clip(self, reason="manual_takeover"):
        """Flush the buffered ~5 s clip to MP4 + CSV inside data/recordings/disengagements/YYYY-MM-DD/."""
        if not self.ring:
            return None
        safe_reason = "".join(c if c.isalnum() or c in "-_" else "_" for c in reason)[:32]
        now_dt = datetime.now()
        day_dir = now_dt.strftime("%Y-%m-%d")
        time_tag = now_dt.strftime("%H%M%S")
        clip_dir = os.path.join(self.out_root, day_dir, f"{time_tag}_{safe_reason}")
        os.makedirs(clip_dir, exist_ok=True)

        # Save buffered Drive debug frames as a compact MP4 video for instant review.
        frames = [item[1] for item in self.ring]
        h, w = frames[0].shape[:2]
        vid_path = os.path.join(clip_dir, "clip.mp4")
        writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
        for f in frames:
            writer.write(f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h)))
        writer.release()

        # Save aligned per-frame telemetry CSV alongside the video.
        csv_path = os.path.join(clip_dir, "trace.csv")
        rows = [item[2] for item in self.ring]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_csv.writeheader()
            w_csv.writerows(rows)

        print(f"\n[CLIP SAVED] {len(frames)} frames -> {clip_dir}")
        return clip_dir

    def print_summary(self):
        """Print shadow-mode steering error and phantom-brake rate on exit."""
        if not self.ticks:
            return
        parts = [f"Shadow summary ({self.ticks} ticks)"]
        if self.steer_samples:
            parts.append(f"steer MAE {self.steer_abs_err_sum / self.steer_samples:.3f}")
        if self.brake_ticks:
            rate = 100.0 * self.phantom_brakes / self.brake_ticks
            parts.append(f"BRAKE ticks {self.brake_ticks} (likely phantom {self.phantom_brakes}, {rate:.0f}%)")
        print(" | ".join(parts))


class SessionRecorder:
    """Asynchronous full-session MP4 + CSV recorder (adds ~0 ms to the 20 Hz control loop).

    Runs disk encoding on a dedicated background thread so saving an entire FSD or detect
    session never introduces I/O jitter or trips the 300 ms controller watchdog.
    """

    def __init__(self, tag="fsd", fps=20.0,
                 out_root=os.path.join("data", "recordings", "sessions")):
        """Create the dated session folder (YYYY-MM-DD/HHMMSS_<tag>) and start the background writer."""
        now_dt = datetime.now()
        day_dir = now_dt.strftime("%Y-%m-%d")
        time_tag = now_dt.strftime("%H%M%S")
        safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:24]
        self.session_dir = os.path.join(out_root, day_dir, f"{time_tag}_{safe_tag}")
        os.makedirs(self.session_dir, exist_ok=True)
        self.fps = fps
        self._start_t = time.perf_counter()
        self._queue: queue.Queue = queue.Queue(maxsize=240)
        self.frames_written = 0
        self.frames_dropped = 0
        self._closed = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print(f"[REC] Recording full session -> ./{self.session_dir}")

    def push(self, canvas_bgr, row):
        """Queue one Drive debug frame and its telemetry row without blocking the control loop."""
        if self._closed:
            return
        try:
            self._queue.put_nowait((canvas_bgr.copy(), row))
        except queue.Full:
            self.frames_dropped += 1

    def _worker(self):
        """Background thread: writes queued frames to session.mp4 and rows to trace.csv."""
        writer = None
        csv_file = None
        csv_writer = None
        shape = None
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                frame, row = item
                if writer is None:
                    h, w = frame.shape[:2]
                    shape = (h, w)
                    vid_path = os.path.join(self.session_dir, "session.mp4")
                    writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    csv_path = os.path.join(self.session_dir, "trace.csv")
                    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
                    csv_writer = csv.DictWriter(csv_file, fieldnames=["frame", "t_rel"] + list(row.keys()))
                    csv_writer.writeheader()

                if frame.shape[:2] != shape:
                    frame = cv2.resize(frame, (shape[1], shape[0]))
                writer.write(frame)
                out_row = {"frame": self.frames_written, "t_rel": f"{time.perf_counter() - self._start_t:.3f}", **row}
                csv_writer.writerow(out_row)
                self.frames_written += 1
        finally:
            if writer is not None:
                writer.release()
            if csv_file is not None:
                csv_file.close()

    def close(self):
        """Flush all remaining queued frames and finalize the MP4 file cleanly."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=15.0)
        drop_txt = f" ({self.frames_dropped} dropped)" if self.frames_dropped else ""
        print(f"[SESSION SAVED] {self.frames_written} frames{drop_txt} -> ./{self.session_dir}")
