"""
record.py - behavior-cloning data recorder for GTA 6 via chiaki-ng Remote Play.

Captures the chiaki-ng window, reads your controller, crops/resizes each frame,
and writes one HDF5 file per episode:  data/ep_YYYYmmdd_HHMMSS.h5
    frames   (N, H, W, 3) uint8 RGB
    controls (N, 3)       float32  [steer -1..1, throttle 0..1, brake 0..1]
    t        (N,)         float64  perf_counter seconds (for label-shift experiments)

Modes:
    python record.py --probe        show controller axes live (confirm the mapping)
    python record.py --check-crop   save one frame with the crop box drawn on it
    python record.py                record

Global hotkeys (work while chiaki-ng has focus):
    F9   start / stop an episode
    F10  stop and DELETE the current episode (crash, bad take)
    F12  quit
"""
import argparse
import os
import shutil
import sys
import time
from datetime import datetime

# Allow SDL/pygame to keep reading the DualSense while chiaki-ng has OS focus.
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import cv2
import h5py
import numpy as np
import pygame

from capture import Grabber, client_region, find_window, pressed

# ---------------- config ----------------
WINDOW_TITLE = "chiaki"          # substring of the stream window title (case-insensitive)
HZ = 20                          # sample rate; matches the 20 Hz driving control loop
OUT_W, OUT_H = 200, 66           # PilotNet-style compact input size for behavior cloning
CROP = (0.35, 0.80, 0.12, 0.88)  # top, bottom, left, right fractions (removes sky/hood/edges)
AXIS_STEER, AXIS_BRAKE, AXIS_THROTTLE = 0, 4, 5  # left stick X, L2, R2 (verify with --probe)
DATA_DIR = "data"
FLUSH_EVERY = 100                # buffer N frames in RAM before writing a chunk to disk
MIN_EPISODE_S = 2                # shorter episodes are auto-deleted as accidental taps

VK_F9, VK_F10, VK_F12 = 0x78, 0x79, 0x7B


def preprocess(frame):
    """Crop the forward road region and downscale to (OUT_W, OUT_H) RGB for training."""
    h, w = frame.shape[:2]
    t, b, l, r = CROP
    crop = frame[int(t * h):int(b * h), int(l * w):int(r * w)]
    # INTER_AREA averages pixels cleanly when shrinking, avoiding jagged aliasing artifacts.
    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


# ---------------- controller + hotkeys ----------------
def open_joystick(idx):
    """Initialize pygame's joystick subsystem and open the physical controller at index `idx`."""
    pygame.init()
    pygame.joystick.init()
    n = pygame.joystick.get_count()
    if n == 0:
        sys.exit("No controller found. Plug it in (USB) and close Steam if it is running.")
    for i in range(n):
        print(f"  [{i}] {pygame.joystick.Joystick(i).get_name()}")
    js = pygame.joystick.Joystick(idx)
    js.init()
    print("Using controller:", js.get_name())
    return js


def trigger(v):
    """Convert an SDL trigger axis from [-1..+1] (rest..full press) to [0..1]."""
    return (v + 1) / 2


def read_controls(js):
    """Poll SDL events and return [steer, throttle, brake] as a float32 NumPy vector."""
    pygame.event.pump()
    return np.array([js.get_axis(AXIS_STEER),
                     trigger(js.get_axis(AXIS_THROTTLE)),
                     trigger(js.get_axis(AXIS_BRAKE))], dtype=np.float32)


# ---------------- storage ----------------
class Episode:
    """Streams one driving episode to a compressed, chunked HDF5 file on disk."""

    def __init__(self):
        """Create the timestamped HDF5 file with resizable datasets for frames, controls, and timestamps."""
        os.makedirs(DATA_DIR, exist_ok=True)
        self.path = os.path.join(DATA_DIR, datetime.now().strftime("ep_%Y%m%d_%H%M%S.h5"))
        self.f = h5py.File(self.path, "w")
        shape = (OUT_H, OUT_W, 3)
        # Resizable datasets (maxshape starts with None) let episodes grow without pre-allocating size.
        # LZF compression keeps image storage fast enough for real-time 20 Hz recording.
        self.ds = (
            self.f.create_dataset("frames", (0, *shape), np.uint8, maxshape=(None, *shape),
                                  chunks=(32, *shape), compression="lzf"),
            self.f.create_dataset("controls", (0, 3), np.float32, maxshape=(None, 3)),
            self.f.create_dataset("t", (0,), np.float64, maxshape=(None,)),
        )
        self.f.attrs.update(hz=HZ, crop=CROP, columns="steer,throttle,brake")
        self.buf = ([], [], [])
        self.n = 0

    def add(self, frame, ctrl, t):
        """Append one (frame, controls, timestamp) sample to RAM and flush every FLUSH_EVERY samples."""
        for b, x in zip(self.buf, (frame, ctrl, t)):
            b.append(x)
        if len(self.buf[0]) >= FLUSH_EVERY:
            self.flush()

    def flush(self):
        """Write buffered RAM samples to the HDF5 datasets in one contiguous resize/write."""
        k = len(self.buf[0])
        if not k:
            return
        for ds, b in zip(self.ds, self.buf):
            ds.resize(self.n + k, axis=0)
            ds[self.n:] = np.asarray(b)
            b.clear()
        self.n += k

    def close(self, keep=True):
        """Flush and close the file; delete it if discarded or shorter than MIN_EPISODE_S.

        Returns True if the episode file was kept on disk.
        """
        self.flush()
        self.f.close()
        if keep and self.n >= HZ * MIN_EPISODE_S:
            return True
        os.remove(self.path)
        return False


# ---------------- modes ----------------
def probe(js, joystick_index):
    """Print live controller axis values and pressed buttons so you can verify DualSense mappings."""
    from pygame._sdl2 import controller

    # Ask SDL's GameController database for human-readable DualSense names (LX, L2, R2, etc.).
    controller.init()
    pad = controller.Controller(joystick_index) if controller.is_controller(joystick_index) else None
    mapping = pad.get_mapping() if pad is not None else {}
    labels = {
        "leftx": "LX", "lefty": "LY", "rightx": "RX", "righty": "RY",
        "lefttrigger": "L2", "righttrigger": "R2",
        "leftshoulder": "L1", "rightshoulder": "R1", "leftstick": "L3", "rightstick": "R3",
        "a": "Cross", "b": "Circle", "x": "Square", "y": "Triangle",
        "back": "Create", "start": "Options", "guide": "PS", "touchpad": "Touchpad",
        "misc1": "Mute", "dpup": "D-pad Up", "dpdown": "D-pad Down",
        "dpleft": "D-pad Left", "dpright": "D-pad Right",
    } if "DualSense" in js.get_name() else {}
    names = {binding: labels.get(control, control)
             for control, binding in mapping.items()
             if control not in ("crc", "platform")}
    axes = [names.get(f"a{i}", f"A{i}") for i in range(js.get_numaxes())]
    buttons = [names.get(f"b{i}", f"B{i}") for i in range(js.get_numbuttons())]

    print(f"Recorder uses axis {AXIS_STEER} for steer, {AXIS_BRAKE} for brake, "
          f"and {AXIS_THROTTLE} for throttle.")
    print("Move sticks, pull triggers, or hold a button. Ctrl+C to stop.")
    width = 0
    while True:
        pygame.event.pump()
        values = " ".join(f"{label}:{js.get_axis(i):+.2f}" for i, label in enumerate(axes))
        down = ", ".join(label for i, label in enumerate(buttons) if js.get_button(i))
        line = f"{values} | {down or '-'}"
        limit = shutil.get_terminal_size().columns - 1  # leave room before the wrap column
        print(f"\r{line.ljust(width)[:limit]}", end="", flush=True)
        width = len(line)
        time.sleep(0.05)


def check_crop(grab):
    """Capture one frame and save crop_full.png + crop_out.png so you can verify the model's view."""
    frame = None
    for _ in range(40):  # first dxcam grab can return None until a new desktop frame arrives
        frame = grab.grab()
        if frame is not None:
            break
        time.sleep(0.05)
    if frame is None:
        sys.exit("Could not capture a frame. Is the chiaki-ng window visible on the main monitor?")

    # Draw the red crop rectangle on the full frame and save a 4x zoomed preview of the downscaled output.
    h, w = frame.shape[:2]
    t, b, l, r = CROP
    vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    cv2.rectangle(vis, (int(l * w), int(t * h)), (int(r * w), int(b * h)), (0, 0, 255), 3)
    cv2.imwrite("crop_full.png", vis)
    out = cv2.cvtColor(preprocess(frame), cv2.COLOR_RGB2BGR)
    cv2.imwrite("crop_out.png", cv2.resize(out, (OUT_W * 4, OUT_H * 4), interpolation=cv2.INTER_NEAREST))
    aspect = (r - l) * w / ((b - t) * h)
    print(f"Window {w}x{h}. Saved crop_full.png and crop_out.png (4x zoom).")
    print(f"Crop aspect {aspect:.2f} vs output {OUT_W / OUT_H:.2f}: keep them close to avoid stretching.")


def status(ep, hz, c):
    """Overwrite the console status line with recording state, actual loop Hz, and live controls."""
    state = f"REC {ep.n + len(ep.buf[0]):6d} fr" if ep else "idle         "
    print(f"\r{state} | {hz:4.1f} Hz | steer {c[0]:+.2f}  gas {c[1]:.2f}  brake {c[2]:.2f}   ",
          end="", flush=True)


def record(js, grab):
    """Run the 20 Hz recording loop controlled by F9 (start/stop), F10 (discard), and F12 (quit)."""
    print("\nF9 start/stop episode | F10 discard episode | F12 quit\n")
    period = 1 / HZ
    ep, saved = None, 0
    ticks, last_status = 0, time.perf_counter()
    next_t = time.perf_counter()
    try:
        while not pressed(VK_F12):
            # Toggle recording on/off with F9.
            if pressed(VK_F9):
                if ep:
                    saved += ep.close()
                    print(f"\nsaved {ep.path} ({ep.n} frames)" if ep.n >= HZ * MIN_EPISODE_S
                          else "\ntoo short, dropped")
                    ep = None
                else:
                    # SDL reports uninitialized triggers as 0.0 (half-pressed) until pulled once.
                    if 0.0 in (js.get_axis(AXIS_THROTTLE), js.get_axis(AXIS_BRAKE)):
                        print("\n! a trigger reads exactly 0.0 (should rest at -1). Pull both triggers once.")
                    ep = Episode()
                    print(f"\nrecording -> {ep.path}")

            # Discard the active episode immediately with F10 (e.g. after a crash).
            if pressed(VK_F10) and ep:
                ep.close(keep=False)
                ep = None
                print("\ndiscarded")

            # Sample frame and controls back-to-back so timestamps stay tightly paired.
            frame = grab.grab()
            ctrl = read_controls(js)
            now = time.perf_counter()
            if ep and frame is not None:
                ep.add(preprocess(frame), ctrl, now)

            # Refresh the console status once per second.
            ticks += 1
            if now - last_status >= 1:
                status(ep, ticks / (now - last_status), ctrl)
                ticks, last_status = 0, now

            # Drift-free fixed-rate pacing: sleep until the next scheduled tick without bursting on lag.
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()
    finally:
        if ep:
            saved += ep.close()
        print(f"\nDone. {saved} episode(s) saved this session in ./{DATA_DIR}")


def main():
    """Parse CLI arguments and dispatch to --probe, --check-crop, or live recording."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="show raw controller axes")
    ap.add_argument("--check-crop", action="store_true", help="save one frame with the crop drawn")
    ap.add_argument("--joy", type=int, default=0, help="controller index from the printed list")
    a = ap.parse_args()

    if a.probe:
        return probe(open_joystick(a.joy), a.joy)

    hwnd, title = find_window(WINDOW_TITLE)
    region = client_region(hwnd)
    print(f"Capturing '{title}' at {region}. Don't move or resize it while recording.")
    grab = Grabber(region)
    if a.check_crop:
        return check_crop(grab)
    record(open_joystick(a.joy), grab)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
