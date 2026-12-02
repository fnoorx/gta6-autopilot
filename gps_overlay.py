"""Transparent game annotations that stay above chiaki-ng and out of capture."""

import ctypes
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes

from capture import client_region


user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
user32.GetAncestor.restype = wintypes.HWND
user32.GetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int)
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
user32.GetWindow.argtypes = (wintypes.HWND, wintypes.UINT)
user32.GetWindow.restype = wintypes.HWND
user32.IsIconic.argtypes = (wintypes.HWND,)
user32.IsWindowVisible.argtypes = (wintypes.HWND,)
user32.SetWindowPos.argtypes = (
    wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, wintypes.UINT,
)
user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)


class GpsOverlay:
    def __init__(self, game_hwnd):
        if sys.getwindowsversion().build < 19041:
            raise RuntimeError("Capture exclusion requires Windows 10 version 2004 or later")
        self.game_hwnd = game_hwnd
        self.region = None
        self.enabled = True
        self.key_lock = threading.Lock()
        self.last_toggle = float("-inf")
        self.root = tk.Tk()
        self.root.title("GPS overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-alpha", 0.0)
        self.root.configure(background="#ff00ff")
        self.canvas = tk.Canvas(self.root, background="#ff00ff", highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill="both", expand=True)
        self.line = self.canvas.create_line(0, 0, 0, 0, fill="#ffd23c", width=3)
        self.dot = self.canvas.create_oval(0, 0, 0, 0, fill="#ffd23c", outline="#161616", width=2)
        self.root.update()
        self.hwnd = user32.GetAncestor(self.root.winfo_id(), 2)  # GA_ROOT
        try:
            exstyle = user32.GetWindowLongPtrW(self.hwnd, -20)
            # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW.
            user32.SetWindowLongPtrW(self.hwnd, -20, exstyle | 0x080800A0)
            user32.SetWindowLongPtrW(self.hwnd, -8, game_hwnd)  # GWLP_HWNDPARENT sets the owner.
            if user32.GetWindow(self.hwnd, 4) != game_hwnd:  # GW_OWNER
                raise RuntimeError("Windows could not attach the GPS overlay to chiaki-ng")
            if not user32.SetWindowDisplayAffinity(self.hwnd, 0x11):  # WDA_EXCLUDEFROMCAPTURE
                raise ctypes.WinError(ctypes.get_last_error())
            self.root.attributes("-transparentcolor", "#ff00ff", "-alpha", 1.0)
            user32.ShowWindow(self.hwnd, 0)  # Hide until positioned over the game.
        except (OSError, RuntimeError, tk.TclError):
            self.close()
            raise

    def toggle(self):
        with self.key_lock:
            now = time.monotonic()
            if now - self.last_toggle < 0.2:
                return
            self.last_toggle = now
            self.enabled = not self.enabled
            print(f"GPS overlay {'on' if self.enabled else 'off'}")

    def update(self, frame_region, player, target):
        left, top, right, bottom = frame_region
        if (not self.enabled or target is None or user32.IsIconic(self.game_hwnd)
                or not user32.IsWindowVisible(self.game_hwnd)
                or client_region(self.game_hwnd) != frame_region):
            if self.region is not None:
                user32.ShowWindow(self.hwnd, 0)
                self.region = None
            self.root.update_idletasks()
            return
        self.canvas.coords(self.line, *player, *target)
        x, y = target
        self.canvas.coords(self.dot, x - 7, y - 7, x + 7, y + 7)
        if self.region != frame_region:
            width, height = right - left, bottom - top
            self.canvas.configure(width=width, height=height)
            self.root.geometry(f"{width}x{height}")
            self.root.update_idletasks()
            # Keep the overlay above its owner without raising or activating the game.
            if not user32.SetWindowPos(self.hwnd, 0, left, top, width, height, 0x0250):
                raise ctypes.WinError(ctypes.get_last_error())
            self.region = frame_region
            self.root.update()
        # OpenCV pumps the thread's Windows messages, including the debug hotkeys.
        self.root.update_idletasks()

    def close(self):
        self.root.destroy()
