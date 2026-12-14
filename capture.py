"""Windows client-area capture and global hotkeys for the chiaki-ng scripts."""
import ctypes
import sys
from ctypes import wintypes

import cv2
import numpy as np


# Tell Windows we want real physical pixel coordinates instead of DPI-scaled
# virtual coordinates (otherwise crops and overlays drift on 125%/150% monitors).
user32 = ctypes.windll.user32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 2 = Per-Monitor DPI Aware
except Exception:
    user32.SetProcessDPIAware()


# ---------------- window + capture ----------------
def find_window(substr):
    """Find the first visible window whose title contains `substr` (case-insensitive).

    Returns (hwnd, title) where `hwnd` is the Win32 window handle, or exits with
    a list of visible windows if no match is found.
    """
    found = []

    # EnumWindows invokes this C-compatible callback once per top-level window.
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(cb, 0)
    for hwnd, title in found:
        if substr.lower() in title.lower():
            return hwnd, title
    print(f"No window containing '{substr}'. Visible windows:")
    for _, title in found:
        print("   ", title)
    sys.exit(1)


def client_region(hwnd):
    """Return (left, top, right, bottom) of a window's inner content area in screen pixels.

    Uses GetClientRect + ClientToScreen so the window's title bar and borders
    are excluded from capture and overlay positioning.
    """
    r = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, pt.x + r.right, pt.y + r.bottom


class Grabber:
    """Fast multi-monitor screen-region grabber returning RGB NumPy arrays.

    Prefers dxcam (GPU Desktop Duplication API, ~few ms) and automatically picks
    the right monitor output for any window position. Falls back to mss if dxcam
    cannot initialize.
    """

    def __init__(self, region):
        """Initialize capture backends and remember the initial (l, t, r, b) virtual-screen region."""
        self.last = None
        self.region = region
        self._dxcam = None
        self._outputs = []   # list of (device_idx, output_idx, (left, top, right, bottom))
        self._cams = {}      # cache of (device_idx, output_idx) -> dxcam instance
        self._sct = None

        try:
            # Query DXGI for every connected monitor and its exact virtual-desktop rectangle.
            import dxcam
            factory = getattr(dxcam, "__factory")
            for dev_i, outputs in enumerate(factory.outputs):
                for out_i, out in enumerate(outputs):
                    r = out.desc.DesktopCoordinates
                    self._outputs.append((dev_i, out_i, (r.left, r.top, r.right, r.bottom)))
            self._dxcam = dxcam
        except Exception as e:
            print(f"dxcam unavailable ({e}), using mss")
            import mss
            self._sct = mss.MSS()

    def _find_output(self, region):
        """Return (device_idx, output_idx, bounds) for the monitor containing the center of `region`."""
        l, t, r, b = region
        cx, cy = (l + r) // 2, (t + b) // 2
        for entry in self._outputs:
            ml, mt, mr, mb = entry[2]
            if ml <= cx < mr and mt <= cy < mb:
                return entry
        # Fallback: pick whichever monitor has the largest overlap with `region`.
        best, best_area = None, 0
        for entry in self._outputs:
            ml, mt, mr, mb = entry[2]
            area = max(0, min(r, mr) - max(l, ml)) * max(0, min(b, mb) - max(t, mt))
            if area > best_area:
                best, best_area = entry, area
        return best

    def _grab_region(self, region):
        """Capture `region` from the matching dxcam monitor (or mss fallback) in RGB order."""
        if self._dxcam is not None:
            hit = self._find_output(region)
            if hit is None:
                return None
            dev_i, out_i, (ml, mt, mr, mb) = hit
            # Clamp to this monitor and convert virtual-screen coords to monitor-local coords.
            l, t = max(ml, region[0]), max(mt, region[1])
            r, b = min(mr, region[2]), min(mb, region[3])
            if r <= l or b <= t:
                return None
            key = (dev_i, out_i)
            cam = self._cams.get(key)
            if cam is None:
                try:
                    cam = self._dxcam.create(device_idx=dev_i, output_idx=out_i, output_color="RGB")
                    self._cams[key] = cam
                except Exception as e:
                    print(f"dxcam output {key} unavailable ({e}), falling back to mss")
                    self._dxcam = None
                    if self._sct is None:
                        import mss
                        self._sct = mss.MSS()
                    return self._grab_region(region)
            return cam.grab(region=(l - ml, t - mt, r - ml, b - mt))

        # Fallback: mss accepts virtual-desktop coordinates directly (including negative left/top).
        l, t, r, b = region
        if r <= l or b <= t:
            return None
        mon = {"left": l, "top": t, "width": r - l, "height": b - t}
        return cv2.cvtColor(np.asarray(self._sct.grab(mon)), cv2.COLOR_BGRA2RGB)

    def grab_new(self, region=None):
        """Grab a fresh frame, or return None if the screen hasn't changed (or region is invalid).

        Use this when you specifically need to detect a new visual change (e.g. latency tests).
        """
        if region is not None and region != self.region:
            # Reset cached frame when the window moves, resizes, or changes monitors.
            self.region = region
            self.last = None
        if self.region is None:
            return None
        return self._grab_region(self.region)

    def grab(self, region=None):
        """Grab the latest frame, repeating the last cached frame if the screen is static.

        dxcam returns None when no pixels changed; caching `self.last` keeps fixed-rate
        driving and recording loops running smoothly even when the car is stopped.
        """
        f = self.grab_new(region)
        if f is not None:
            self.last = f
        return self.last


# ---------------- global hotkeys ----------------
# Tracks previous down/up state per virtual-key code for rising-edge detection.
_key_prev = {}


def key_down(vk):
    """Return True if virtual key `vk` is currently held down anywhere in Windows."""
    # High bit (0x8000) of GetAsyncKeyState means the key is physically down right now.
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def pressed(vk):
    """Return True once per key press (rising edge), regardless of which window has focus."""
    down = key_down(vk)
    was = _key_prev.get(vk, False)
    _key_prev[vk] = down
    return down and not was
