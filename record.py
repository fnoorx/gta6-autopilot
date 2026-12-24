"""
record.py - Milestone 6 navigation-conditioned driving data recorder for GTA 6 via chiaki-ng.

Captures unobstructed chiaki-ng frames and physical DualSense inputs at 20 Hz, and streams
compressed, chunked HDF5 v2 episodes to:  data/episodes/ep_YYYYmmdd_HHMMSS.h5
    frames    (N, 144, 256, 3) uint8   16:9 road-crop RGB
    minimap   (N, 96, 160, 3)  uint8   unobstructed GTA minimap RGB
    controls  (N, 3)           float32 [steer -1..1, throttle 0..1, brake 0..1]
    gps       (N, 3)           float32 [heading_deg, bend_deg, car_yaw_deg] (NaN if no route)
    valid     (N,)             uint8   1 = clean driving frame, 0 = discarded via F10 oops key
    t         (N,)             float64 perf_counter seconds (for stacking & ~300 ms lag shift)

Modes:
    python record.py --probe                    show live DualSense axes to confirm mapping
    python record.py --check-crop               save crop_full.png + crop_out.png preview
    python record.py --tag daytime_city         record clean 5-min auto-split episodes
    python record.py --inspect data/episodes/   audit saved episodes (valid %, GPS %, steer stats)

Global hotkeys (work while chiaki-ng has focus):
    F9              start / stop recording
    F10 (1 tap)     discard the last 5 seconds (marks valid=0, keeps recording)
    F10 (2 taps)    delete the entire active episode (within 1.0 s of first tap)
    F12             save & quit
"""
import argparse
from datetime import datetime
import glob
import os
import shutil
import sys
import threading
import time

# Allow SDL/pygame to keep reading the DualSense while chiaki-ng has OS focus.
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import cv2
import h5py
import numpy as np
import pygame

from capture import Grabber, client_region, find_window, pressed
from drive_test import RouteTracker, minimap_bounds, minimap_crop

# ---------------- config ----------------
SCHEMA_VERSION = 2
WINDOW_TITLE = "chiaki"          # substring of the stream window title (case-insensitive)
HZ = 20                          # sample rate; matches the 20 Hz driving control loop
OUT_W, OUT_H = 256, 144          # 16:9 front-road input size for compact vision backbones
MM_W, MM_H = 160, 96             # minimap input size preserving GTA's ~1.7:1 minimap aspect
CROP = (0.10, 0.96, 0.00, 1.00)  # full-width road + intersections + traffic lights (trims top toast)
AXIS_STEER, AXIS_BRAKE, AXIS_THROTTLE = 0, 4, 5  # left stick X, L2, R2 (verify with --probe)
DATA_DIR = os.path.join("data", "episodes")
FLUSH_EVERY = 100                # buffer N frames in RAM before flushing a chunk to HDF5
MIN_EPISODE_S = 3                # shorter episodes are auto-deleted as accidental taps
DISCARD_WINDOW_S = 5.0           # single-tap F10 marks the trailing 5 seconds invalid
DOUBLE_TAP_S = 1.0               # second F10 within this window deletes the entire active episode
DEFAULT_SPLIT_S = 300.0          # auto-split every 5 minutes for clean held-out validation sets

VK_F9, VK_F10, VK_F12 = 0x78, 0x79, 0x7B


def _beep(tones):
    """Play non-blocking Windows feedback tones [(freq_hz, dur_ms), ...] on a daemon thread."""
    def _run():
        try:
            import winsound
            for freq, dur in tones:
                winsound.Beep(freq, dur)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def preprocess_road(frame):
    """Crop the forward road region and downscale to (OUT_W, OUT_H) RGB for policy training."""
    h, w = frame.shape[:2]
    t, b, l, r = CROP
    crop = frame[int(t * h):int(b * h), int(l * w):int(r * w)]
    # INTER_AREA averages pixels cleanly when shrinking, avoiding jagged lane/curb aliasing.
    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


def preprocess_minimap(mm_rgb):
    """Resize the unobstructed minimap crop cleanly to (MM_W, MM_H) RGB."""
    return cv2.resize(mm_rgb, (MM_W, MM_H), interpolation=cv2.INTER_AREA)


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
    return float(np.clip((v + 1.0) * 0.5, 0.0, 1.0))


def read_controls(js):
    """Poll SDL events and return [steer, throttle, brake] as a float32 NumPy vector."""
    pygame.event.pump()
    steer = float(np.clip(js.get_axis(AXIS_STEER), -1.0, 1.0))
    return np.array([steer,
                     trigger(js.get_axis(AXIS_THROTTLE)),
                     trigger(js.get_axis(AXIS_BRAKE))], dtype=np.float32)


# ---------------- storage ----------------
class Episode:
    """Streams one v2 driving episode to a compressed, chunked HDF5 file on disk."""

    def __init__(self, data_dir=DATA_DIR, tag="daytime_city", camera="chase_high"):
        """Create the timestamped HDF5 file with resizable v2 datasets and metadata attrs."""
        os.makedirs(data_dir, exist_ok=True)
        stamp = datetime.now().strftime("ep_%Y%m%d_%H%M%S")
        path = os.path.join(data_dir, f"{stamp}.h5")
        # Avoid filename collision if auto-split rolls over within the same wall-clock second.
        if os.path.exists(path):
            path = os.path.join(data_dir, f"{stamp}_{int(time.perf_counter() * 100) % 100:02d}.h5")
        self.path = path
        self.f = h5py.File(self.path, "w")

        f_shape = (OUT_H, OUT_W, 3)
        m_shape = (MM_H, MM_W, 3)
        # Resizable datasets (maxshape starts with None) let episodes grow without pre-allocation.
        # LZF compression keeps image writes fast enough for rock-solid 20 Hz recording.
        self.ds_frames = self.f.create_dataset(
            "frames", (0, *f_shape), np.uint8, maxshape=(None, *f_shape),
            chunks=(32, *f_shape), compression="lzf",
        )
        self.ds_minimap = self.f.create_dataset(
            "minimap", (0, *m_shape), np.uint8, maxshape=(None, *m_shape),
            chunks=(32, *m_shape), compression="lzf",
        )
        self.ds_controls = self.f.create_dataset("controls", (0, 3), np.float32, maxshape=(None, 3))
        self.ds_gps = self.f.create_dataset("gps", (0, 3), np.float32, maxshape=(None, 3))
        self.ds_valid = self.f.create_dataset("valid", (0,), np.uint8, maxshape=(None,))
        self.ds_t = self.f.create_dataset("t", (0,), np.float64, maxshape=(None,))

        self._datasets = (
            self.ds_frames, self.ds_minimap, self.ds_controls,
            self.ds_gps, self.ds_valid, self.ds_t,
        )
        self.f.attrs.update(
            schema_version=SCHEMA_VERSION,
            hz=HZ,
            crop=CROP,
            frame_size=(OUT_W, OUT_H),
            minimap_size=(MM_W, MM_H),
            controls_cols="steer,throttle,brake",
            gps_cols="heading,bend,car_yaw",
            tag=tag,
            camera=camera,
        )
        self.buf = ([], [], [], [], [], [])
        self.n = 0            # frames already flushed to disk
        self.discarded = 0    # total frames marked valid=0 via F10

    @property
    def total_frames(self):
        """Total frames captured in this episode so far (flushed + RAM buffer)."""
        return self.n + len(self.buf[0])

    @property
    def valid_frames(self):
        """Approximate count of clean valid=1 frames in this episode."""
        return max(0, self.total_frames - self.discarded)

    def add(self, road_rgb, mm_rgb, ctrl, gps_vec, t, valid=1):
        """Append one synchronized sample to RAM and flush every FLUSH_EVERY frames."""
        for b, x in zip(self.buf, (road_rgb, mm_rgb, ctrl, gps_vec, np.uint8(valid), t)):
            b.append(x)
        if len(self.buf[0]) >= FLUSH_EVERY:
            self.flush()

    def discard_recent(self, seconds=DISCARD_WINDOW_S):
        """Mark the trailing `seconds` of frames as valid=0 across both RAM buffer and HDF5 disk.

        Returns the number of newly invalidated frames.
        """
        want = max(1, round(seconds * HZ))
        newly_bad = 0

        # 1. Invalidate trailing frames still sitting in the RAM buffer first.
        buf_valid = self.buf[4]
        i = len(buf_valid) - 1
        while i >= 0 and want > 0:
            if buf_valid[i] != 0:
                buf_valid[i] = np.uint8(0)
                newly_bad += 1
            i -= 1
            want -= 1

        # 2. If the 5-second window crosses the last flush boundary, patch flushed HDF5 rows too.
        if want > 0 and self.n > 0:
            start = max(0, self.n - want)
            prev = self.ds_valid[start:self.n]
            newly_bad += int(np.sum(prev != 0))
            self.ds_valid[start:self.n] = 0

        self.discarded += newly_bad
        return newly_bad

    def flush(self):
        """Write buffered RAM samples to the HDF5 datasets in one contiguous resize/write."""
        k = len(self.buf[0])
        if not k:
            return
        for ds, b in zip(self._datasets, self.buf):
            ds.resize(self.n + k, axis=0)
            ds[self.n:] = np.asarray(b)
            b.clear()
        self.n += k

    def close(self, keep=True):
        """Flush and close the file; delete it if discarded or shorter than MIN_EPISODE_S.

        Returns True if the episode file was kept on disk.
        """
        self.flush()
        valid_count = int(np.sum(self.ds_valid[:] > 0)) if self.n > 0 else 0
        self.f.attrs["valid_frames"] = valid_count
        self.f.attrs["total_frames"] = self.n
        self.f.close()
        if keep and valid_count >= HZ * MIN_EPISODE_S:
            return True
        try:
            os.remove(self.path)
        except OSError:
            pass
        return False


# ---------------- modes ----------------
def probe(js, joystick_index):
    """Print live controller axis values and pressed buttons so you can verify DualSense mappings."""
    from pygame._sdl2 import controller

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
        limit = shutil.get_terminal_size().columns - 1
        print(f"\r{line.ljust(width)[:limit]}", end="", flush=True)
        width = len(line)
        time.sleep(0.05)


def check_crop(grab):
    """Capture one frame and save crop_full.png + crop_out.png showing road and minimap crops."""
    frame = None
    for _ in range(40):
        frame = grab.grab()
        if frame is not None:
            break
        time.sleep(0.05)
    if frame is None:
        sys.exit("Could not capture a frame. Is the chiaki-ng window visible?")

    h, w = frame.shape[:2]
    t, b, l, r = CROP
    ml, mt, mr, mb = minimap_bounds(frame)

    vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    cv2.rectangle(vis, (int(l * w), int(t * h)), (int(r * w), int(b * h)), (0, 0, 255), 3)
    cv2.rectangle(vis, (ml, mt), (mr, mb), (255, 220, 0), 3)
    cv2.imwrite("crop_full.png", vis)

    road_bgr = cv2.cvtColor(preprocess_road(frame), cv2.COLOR_RGB2BGR)
    mm_bgr = cv2.cvtColor(preprocess_minimap(minimap_crop(frame)), cv2.COLOR_RGB2BGR)
    # Assemble side-by-side 2x preview so both model inputs are easy to inspect at a glance.
    road_2x = cv2.resize(road_bgr, (OUT_W * 2, OUT_H * 2), interpolation=cv2.INTER_NEAREST)
    mm_2x = cv2.resize(mm_bgr, (MM_W * 2, MM_H * 2), interpolation=cv2.INTER_NEAREST)
    panel = np.zeros((OUT_H * 2, OUT_W * 2 + MM_W * 2 + 12, 3), dtype=np.uint8)
    panel[:, :OUT_W * 2] = road_2x
    panel[:MM_H * 2, OUT_W * 2 + 12:] = mm_2x
    cv2.imwrite("crop_out.png", panel)

    aspect = (r - l) * w / ((b - t) * h)
    print(f"Window {w}x{h}. Saved crop_full.png (red=road, cyan=minimap) and crop_out.png (2x preview).")
    print(f"Road crop aspect {aspect:.2f} vs output {OUT_W / OUT_H:.2f} ({OUT_W}x{OUT_H}) | Minimap {MM_W}x{MM_H}")


def inspect_episodes(target_path):
    """Print dataset health stats (valid frames, GPS coverage, steer distribution) for .h5 files."""
    if os.path.isdir(target_path):
        files = sorted(glob.glob(os.path.join(target_path, "*.h5")))
    else:
        files = [target_path] if os.path.exists(target_path) else sorted(glob.glob(target_path))
    if not files:
        print(f"No .h5 files found at: {target_path}")
        return

    tot_frames, tot_valid, tot_gps = 0, 0, 0
    print(f"{'Episode':24s} | {'Ver':3s} | {'Tag':14s} | {'Dur':6s} | {'Valid':11s} | {'GPS%':4s} | {'|S|>=0.2':8s} | {'MB':5s}")
    print("-" * 96)
    for fp in files:
        mb = os.path.getsize(fp) / (1024 * 1024)
        with h5py.File(fp, "r") as f:
            ver = int(f.attrs.get("schema_version", 1))
            tag = str(f.attrs.get("tag", "-"))[:14]
            n = len(f["t"])
            hz = float(f.attrs.get("hz", HZ))
            dur = n / max(1.0, hz)
            valid = f["valid"][:] > 0 if "valid" in f else np.ones(n, dtype=bool)
            nv = int(np.sum(valid))
            ctrl = f["controls"][:]
            turns = float(np.mean(np.abs(ctrl[valid, 0]) >= 0.20) * 100.0) if nv else 0.0
            if "gps" in f and nv:
                gps_ok = int(np.sum(np.isfinite(f["gps"][valid, 0])))
                gps_pct = 100.0 * gps_ok / nv
            else:
                gps_ok, gps_pct = 0, 0.0
            tot_frames += n
            tot_valid += nv
            tot_gps += gps_ok
            print(f"{os.path.basename(fp):24s} | v{ver:<2d} | {tag:14s} | {dur:5.1f}s | "
                  f"{nv:5d}/{n:<5d} | {gps_pct:3.0f}% | {turns:6.1f}%  | {mb:5.1f}")
    print("-" * 96)
    print(f"TOTAL: {len(files)} file(s) | {tot_valid}/{tot_frames} valid frames "
          f"({tot_valid / HZ / 60.0:.1f} min) | GPS coverage: "
          f"{(100.0 * tot_gps / max(1, tot_valid)):.0f}%")


def status(ep, paused_menu, hz, c, gps_vec):
    """Overwrite the console status line with recording state, menu pause, GPS, and live controls."""
    if ep is None:
        state = "IDLE                        "
    elif paused_menu:
        state = f"PAUSED(menu) {ep.valid_frames:5d}v/{ep.discarded:3d}x"
    else:
        sec = ep.total_frames / HZ
        mm, ss = divmod(int(sec), 60)
        state = f"REC {mm:02d}:{ss:02d}  {ep.valid_frames:5d}v/{ep.discarded:3d}x"
    gps_txt = f"GPS {gps_vec[0]:+4.0f}d" if np.isfinite(gps_vec[0]) else "NO GPS   "
    line = (f"{state} | {hz:4.1f}Hz | {gps_txt} | "
            f"S{c[0]:+.2f} T{c[1]:.2f} B{c[2]:.2f}   ")
    limit = shutil.get_terminal_size().columns - 1
    print(f"\r{line[:limit]}", end="", flush=True)


def record(js, grab, tag="daytime_city", split_s=DEFAULT_SPLIT_S, data_dir=DATA_DIR):
    """Run the 20 Hz v2 recording loop with F9 toggle, F10 5s-oops/double-delete, and auto-pause."""
    print(f"\nTag: {tag} | Auto-split: {split_s / 60.0:.1f} min | Saving to: {data_dir}")
    print("F9 start/stop | F10 (1x) discard last 5s | F10 (2x) delete episode | F12 save & quit\n")
    period = 1.0 / HZ
    tracker = RouteTracker()
    ep, saved = None, 0
    last_f10_t = 0.0
    ticks, last_status = 0, time.perf_counter()
    next_t = time.perf_counter()
    max_frames = round(split_s * HZ) if split_s > 0 else 0

    def _finish_ep(keep=True, announce="saved"):
        nonlocal ep, saved
        if ep is None:
            return
        path, nv, nd = ep.path, ep.valid_frames, ep.discarded
        ok = ep.close(keep=keep)
        if ok:
            saved += 1
            print(f"\n[{announce}] {path} ({nv} valid / {nd} discarded, {nv / HZ:.1f}s)")
        elif not keep:
            print(f"\n[deleted] {os.path.basename(path)}")
        else:
            print("\n[dropped] episode shorter than 3s")
        ep = None

    try:
        while not pressed(VK_F12):
            now = time.perf_counter()

            # F9 toggles recording on / off.
            if pressed(VK_F9):
                if ep is not None:
                    _finish_ep(keep=True, announce="saved")
                    _beep([(660, 80), (480, 100)])
                else:
                    if 0.0 in (js.get_axis(AXIS_THROTTLE), js.get_axis(AXIS_BRAKE)):
                        print("\n! a trigger reads 0.0 (should rest at -1). Pull L2 & R2 once.")
                    tracker.reset()
                    ep = Episode(data_dir=data_dir, tag=tag)
                    print(f"\n[recording] -> {ep.path}")
                    _beep([(520, 70), (780, 90)])

            # F10 single-tap discards last 5s (keeps driving); double-tap deletes entire episode.
            if pressed(VK_F10) and ep is not None:
                if (now - last_f10_t) <= DOUBLE_TAP_S:
                    _finish_ep(keep=False)
                    _beep([(320, 120), (240, 160)])
                    last_f10_t = 0.0
                else:
                    n_bad = ep.discard_recent(DISCARD_WINDOW_S)
                    print(f"\n[oops] marked last {n_bad} frames (~{n_bad / HZ:.1f}s) invalid "
                          f"(tap F10 again within 1s to delete whole episode)")
                    _beep([(380, 110)])
                    last_f10_t = now

            # Sample frame and physical DualSense controls back-to-back for tight pairing.
            frame = grab.grab()
            ctrl = read_controls(js)
            now = time.perf_counter()

            paused_menu = False
            gps_vec = np.array([np.nan, np.nan, 0.0], dtype=np.float32)
            if frame is not None:
                mm_raw = minimap_crop(frame)
                info = tracker.update(mm_raw)
                paused_menu = not tracker.in_gameplay
                if info is not None and info.heading is not None:
                    gps_vec = np.array([info.heading, info.bend, info.car_yaw], dtype=np.float32)
                elif info is not None:
                    gps_vec = np.array([np.nan, np.nan, info.car_yaw], dtype=np.float32)

                if ep is not None and not paused_menu:
                    ep.add(preprocess_road(frame), preprocess_minimap(mm_raw), ctrl, gps_vec, now)
                    # Auto-split seamlessly every 5 minutes so held-out test splits stay clean.
                    if max_frames and ep.total_frames >= max_frames:
                        _finish_ep(keep=True, announce="auto-split saved")
                        ep = Episode(data_dir=data_dir, tag=tag)
                        print(f"[recording] -> {ep.path}")
                        _beep([(740, 60)])

            # Refresh the single-line console HUD once per second.
            ticks += 1
            if now - last_status >= 1.0:
                status(ep, paused_menu, ticks / (now - last_status), ctrl, gps_vec)
                ticks, last_status = 0, now

            # Drift-free fixed-rate 20 Hz pacing.
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()
    finally:
        if ep is not None:
            _finish_ep(keep=True, announce="saved")
        print(f"\nDone. {saved} episode(s) saved this session in {data_dir}")


def main():
    """Parse CLI arguments and dispatch to --probe, --check-crop, --inspect, or live recording."""
    ap = argparse.ArgumentParser(description="GTA 6 20 Hz imitation-learning episode recorder (v2)")
    ap.add_argument("--probe", action="store_true", help="show raw DualSense axes")
    ap.add_argument("--check-crop", action="store_true", help="save crop_full.png and crop_out.png")
    ap.add_argument("--inspect", metavar="PATH", help="audit .h5 episode(s) in a file or directory")
    ap.add_argument("--tag", default="daytime_city", help="dataset label stored in HDF5 attrs")
    ap.add_argument("--max-mins", type=float, default=5.0, help="auto-split episode length in minutes (0=off)")
    ap.add_argument("--joy", type=int, default=0, help="controller index from the printed list")
    a = ap.parse_args()

    if a.inspect:
        return inspect_episodes(a.inspect)
    if a.probe:
        return probe(open_joystick(a.joy), a.joy)

    hwnd, title = find_window(WINDOW_TITLE)
    region = client_region(hwnd)
    print(f"Capturing '{title}' at {region}. Don't move or resize it while recording.")
    grab = Grabber(region)
    if a.check_crop:
        return check_crop(grab)
    record(open_joystick(a.joy), grab, tag=a.tag, split_s=max(0.0, a.max_mins * 60.0))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
