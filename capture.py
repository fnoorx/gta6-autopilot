"""Windows client-area capture and global hotkeys for the chiaki-ng scripts."""
import ctypes
import sys
from ctypes import wintypes

import cv2
import numpy as np


user32 = ctypes.windll.user32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # real pixel coords on scaled displays
except Exception:
    user32.SetProcessDPIAware()


# ---------------- window + capture ----------------
def find_window(substr):
    found = []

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
    """Screen coords (left, top, right, bottom) of the window's content area, no title bar."""
    r = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, pt.x + r.right, pt.y + r.bottom


class Grabber:
    """dxcam if available (fast, GPU), else mss. Returns RGB frames."""

    def __init__(self, region):
        self.last = None
        self.region = region
        try:
            import dxcam
            cam = dxcam.create(output_color="RGB")
            self._grab = lambda region: cam.grab(region=region)
        except Exception as e:
            print(f"dxcam unavailable ({e}), using mss")
            import mss
            sct = mss.mss()

            def grab_mss(region):
                l, t, r, b = region
                mon = {"left": l, "top": t, "width": r - l, "height": b - t}
                return cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2RGB)

            self._grab = grab_mss

    def grab_new(self, region=None):
        if region is not None and region != self.region:
            self.region = region
            self.last = None
        return self._grab(self.region)

    def grab(self, region=None):
        f = self.grab_new(region)    # dxcam returns None when the screen hasn't changed
        if f is not None:
            self.last = f
        return self.last


_key_prev = {}


def key_down(vk):
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def pressed(vk):
    """True once per key press (rising edge), regardless of which window has focus."""
    down = key_down(vk)
    was = _key_prev.get(vk, False)
    _key_prev[vk] = down
    return down and not was
