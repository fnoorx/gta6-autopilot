"""Transparent game annotations that stay above chiaki-ng and out of capture."""

import ctypes
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes

from capture import client_region


# Declare explicit Win32 argument/return types so 64-bit window handles (HWND)
# and pointer-sized style flags are never truncated by ctypes defaults.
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

MAX_BOXES = 20  # pre-allocated canvas box pool (avoids widget churn at 20 Hz)


class GpsOverlay:
    """Click-through transparent overlay anchored above chiaki-ng and hidden from screen capture.

    Draws GPS steering marks plus optional live vehicle boxes, CIPO highlight, forward
    corridor, and HUD state text. Because Windows excludes this window from desktop capture
    (WDA_EXCLUDEFROMCAPTURE), perception never sees its own overlay drawings.
    """

    def __init__(self, game_hwnd):
        """Create the borderless Tkinter canvas, pre-allocate pooled shapes, and apply Win32 flags."""
        if sys.getwindowsversion().build < 19041:
            raise RuntimeError("Capture exclusion requires Windows 10 version 2004 or later")
        self.game_hwnd = game_hwnd
        self.region = None
        self.enabled = True
        self.key_lock = threading.Lock()
        self.last_toggle = float("-inf")

        # Build a borderless window filled with magenta (#ff00ff), which we later mark
        # as 100% transparent so only the drawn shapes remain visible.
        self.root = tk.Tk()
        self.root.title("GPS overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-alpha", 0.0)
        self.root.configure(background="#ff00ff")
        self.canvas = tk.Canvas(self.root, background="#ff00ff", highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill="both", expand=True)

        # Pre-create pooled shapes once and move/recolor them in place every tick (no flicker).
        self.corridor = self.canvas.create_polygon(0, 0, 0, 0, 0, 0, 0, 0,
                                                   fill="", outline="#44d7ff", width=2, state="hidden")
        # 3D ground-projected path rails (left edge, right edge, and bright center spine).
        self.road_left = self.canvas.create_line(0, 0, 0, 0, fill="#30e8ff", width=3,
                                                 capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True,
                                                 state="hidden")
        self.road_right = self.canvas.create_line(0, 0, 0, 0, fill="#30e8ff", width=3,
                                                  capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True,
                                                  state="hidden")
        self.road_path = self.canvas.create_line(0, 0, 0, 0, fill="#d8fbff", width=2,
                                                 capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True,
                                                 state="hidden")
        self.boxes = [
            self.canvas.create_rectangle(0, 0, 0, 0, outline="#45f088", width=2, state="hidden")
            for _ in range(MAX_BOXES)
        ]
        self.labels = [
            self.canvas.create_text(0, 0, text="", fill="#45f088", anchor="sw",
                                    font=("Consolas", 10, "bold"), state="hidden")
            for _ in range(MAX_BOXES)
        ]
        self.hud_text = self.canvas.create_text(18, 18, text="", fill="#45f088", anchor="nw",
                                                font=("Consolas", 13, "bold"), state="hidden")
        self.line = self.canvas.create_line(0, 0, 0, 0, fill="#ffd23c", width=3, state="hidden")
        self.dot = self.canvas.create_oval(0, 0, 0, 0, fill="#ffd23c", outline="#161616",
                                           width=2, state="hidden")
        self.root.update()
        self.hwnd = user32.GetAncestor(self.root.winfo_id(), 2)  # GA_ROOT: top-level window handle

        try:
            # Make the overlay click-through, non-focusable, and hidden from Alt-Tab/taskbar.
            exstyle = user32.GetWindowLongPtrW(self.hwnd, -20)
            # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
            user32.SetWindowLongPtrW(self.hwnd, -20, exstyle | 0x080800A0)

            # Set chiaki-ng as the owner window so the overlay stays directly above it
            # without floating on top of unrelated apps.
            user32.SetWindowLongPtrW(self.hwnd, -8, game_hwnd)  # GWLP_HWNDPARENT
            if user32.GetWindow(self.hwnd, 4) != game_hwnd:  # GW_OWNER
                raise RuntimeError("Windows could not attach the GPS overlay to chiaki-ng")

            # Exclude this overlay from dxcam/mss screen capture so perception sees raw game pixels.
            if not user32.SetWindowDisplayAffinity(self.hwnd, 0x11):  # WDA_EXCLUDEFROMCAPTURE
                raise ctypes.WinError(ctypes.get_last_error())

            # Activate color-key transparency and keep hidden until the first valid update().
            self.root.attributes("-transparentcolor", "#ff00ff", "-alpha", 1.0)
            user32.ShowWindow(self.hwnd, 0)  # SW_HIDE
        except (OSError, RuntimeError, tk.TclError):
            self.close()
            raise

    def toggle(self):
        """Toggle overlay visibility on/off with a 200 ms debounce (safe to call from hotkey thread)."""
        with self.key_lock:
            now = time.monotonic()
            if now - self.last_toggle < 0.2:
                return
            self.last_toggle = now
            self.enabled = not self.enabled
            print(f"GPS overlay {'on' if self.enabled else 'off'}")

    def update(self, frame_region, player, target, perception=None, hud=None,
               road_path=None, road_rails=None):
        """Redraw GPS marks, 3D ground-projected road ribbon, and optional perception boxes/corridor."""
        if frame_region is None:
            return
        left, top, right, bottom = frame_region
        has_content = (target is not None or perception is not None
                       or hud is not None or road_path is not None or road_rails is not None)

        # Hide the overlay if disabled, nothing to draw, or chiaki-ng was minimized/moved.
        if (not self.enabled or not has_content or user32.IsIconic(self.game_hwnd)
                or not user32.IsWindowVisible(self.game_hwnd)
                or client_region(self.game_hwnd) != frame_region):
            if self.region is not None:
                user32.ShowWindow(self.hwnd, 0)
                self.region = None
            self.root.update_idletasks()
            return

        # 1. Update minimap GPS steering line and target dot.
        if player is not None and target is not None:
            self.canvas.coords(self.line, *player, *target)
            x, y = target
            self.canvas.coords(self.dot, x - 7, y - 7, x + 7, y + 7)
            self.canvas.itemconfigure(self.line, state="normal")
            self.canvas.itemconfigure(self.dot, state="normal")
        else:
            self.canvas.itemconfigure(self.line, state="hidden")
            self.canvas.itemconfigure(self.dot, state="hidden")

        # 2. Update 3D ground-projected path ribbon (left/right rails + bright center spine).
        path_color = {"CLEAR": "#22e0ff", "CAUTION": "#ffb830", "BRAKE": "#ff3b3b"}.get(
            perception.cue if perception is not None else "CLEAR", "#22e0ff"
        )
        if road_rails and len(road_rails[0]) >= 2 and len(road_rails[1]) >= 2:
            left_pts, right_pts = road_rails
            self.canvas.coords(self.road_left, *[c for pt in left_pts for c in pt])
            self.canvas.coords(self.road_right, *[c for pt in right_pts for c in pt])
            self.canvas.itemconfigure(self.road_left, fill=path_color, state="normal")
            self.canvas.itemconfigure(self.road_right, fill=path_color, state="normal")
        else:
            self.canvas.itemconfigure(self.road_left, state="hidden")
            self.canvas.itemconfigure(self.road_right, state="hidden")

        if road_path and len(road_path) >= 2:
            flat_path = [coord for pt in road_path for coord in pt]
            self.canvas.coords(self.road_path, *flat_path)
            spine_color = "#e8fdff" if road_rails else path_color
            self.canvas.itemconfigure(self.road_path, fill=spine_color, state="normal")
        else:
            self.canvas.itemconfigure(self.road_path, state="hidden")

        # 3. Update forward corridor and pooled vehicle bounding boxes (CIPO highlighted).
        used = 0
        if perception is not None:
            corridor_color = {"CLEAR": "#44d7ff", "CAUTION": "#ffb830", "BRAKE": "#ff3b3b"}.get(
                perception.cue, "#44d7ff"
            )
            flat = [coord for pt in perception.corridor for coord in pt]
            self.canvas.coords(self.corridor, *flat)
            self.canvas.itemconfigure(self.corridor, outline=corridor_color, state="normal")

            for obj in perception.objects[:MAX_BOXES]:
                x1, y1, x2, y2 = obj.box
                if obj.is_cipo:
                    color = "#ff3b3b" if perception.cue == "BRAKE" else "#ffb830"
                    width = 3
                    ttc = f" {obj.ttc_s:.1f}s" if obj.ttc_s is not None else ""
                    brk = " [BRK]" if obj.brake_lights else ""
                    text = f"#{obj.track_id} LEAD{ttc}{brk}"
                else:
                    color = "#45f088" if obj.cls_name != "person" else "#ff66cc"
                    width = 2
                    text = f"#{obj.track_id} {obj.cls_name}"
                self.canvas.coords(self.boxes[used], x1, y1, x2, y2)
                self.canvas.itemconfigure(self.boxes[used], outline=color, width=width, state="normal")
                self.canvas.coords(self.labels[used], x1 + 2, max(14, y1 - 2))
                self.canvas.itemconfigure(self.labels[used], text=text, fill=color, state="normal")
                used += 1
        else:
            self.canvas.itemconfigure(self.corridor, state="hidden")

        for i in range(used, MAX_BOXES):
            self.canvas.itemconfigure(self.boxes[i], state="hidden")
            self.canvas.itemconfigure(self.labels[i], state="hidden")

        # 3. Update optional top-left HUD state badge.
        if hud:
            hud_color = "#ff3b3b" if "BRAKE" in hud else ("#ffb830" if "CAUTION" in hud else "#45f088")
            self.canvas.itemconfigure(self.hud_text, text=hud, fill=hud_color, state="normal")
        else:
            self.canvas.itemconfigure(self.hud_text, state="hidden")

        # Only resize/reposition the Win32 window when chiaki-ng actually moved or resized.
        if self.region != frame_region:
            width, height = right - left, bottom - top
            self.canvas.configure(width=width, height=height)
            self.root.geometry(f"{width}x{height}")
            self.root.update_idletasks()
            # Flags 0x0250 = SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER
            if not user32.SetWindowPos(self.hwnd, 0, left, top, width, height, 0x0250):
                raise ctypes.WinError(ctypes.get_last_error())
            self.region = frame_region
            self.root.update()

        # Flush Tkinter redraws without blocking; OpenCV's waitKeyEx pumps Win32 messages.
        self.root.update_idletasks()

    def close(self):
        """Destroy the Tkinter overlay window cleanly on exit."""
        self.root.destroy()
