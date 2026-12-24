"""Transparent game annotations that stay above chiaki-ng and out of capture."""

import ctypes
import math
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

# Shared Tesla/OLED dark-glass palette (matched to demo_recorder.py).
HEX_CARD = "#121418"
HEX_CYAN = "#22e0ff"
HEX_SPINE = "#e8fdff"
HEX_GREEN = "#78eb6e"
HEX_AMBER = "#ffc33c"
HEX_RED = "#ff4b4b"
HEX_PED = "#d27deb"
HEX_WHITE = "#f2f5f8"
HEX_MUTED = "#a5acb6"
HEX_GPS = "#ffd23c"
HEX_YAW = "#46ff64"


class GpsOverlay:
    """Click-through transparent overlay anchored above chiaki-ng and hidden from screen capture.

    Uses a sleek, non-distracting dark-glass aesthetic matched to `demo_recorder.py`:
      - Compact top-left status pill (dot + concise state + live speed metric).
      - Clean 3D ground-projected path rails + bright centerline spine.
      - Thin 1 px boxes on non-CIPO vehicles (zero floating label spam); crisp pill badge only
        on the active CIPO when slowing/braking.
      - Forward CIPO corridor hidden during CLEAR cruising when 3D rails are drawn, surfacing
        automatically on CAUTION/BRAKE so the windshield stays clean.
      - Unobstructed minimap GPS target vector + green `car_yaw` nose tick.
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

        # Magenta (#ff00ff) acts as the 100% transparent Win32 color key so only drawn HUD
        # elements float cleanly over chiaki-ng.
        self.root = tk.Tk()
        self.root.title("GPS overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-alpha", 0.0)
        self.root.configure(background="#ff00ff")
        self.canvas = tk.Canvas(self.root, background="#ff00ff", highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill="both", expand=True)

        # Pre-allocate all shapes once and move/recolor in place every tick (zero flicker/GC).
        self.corridor = self.canvas.create_polygon(
            0, 0, 0, 0, 0, 0, 0, 0, fill="", outline=HEX_AMBER, width=1, dash=(6, 4), state="hidden"
        )
        # 3D ground-projected path rails (left edge, right edge, and crisp bright center spine).
        self.road_left = self.canvas.create_line(
            0, 0, 0, 0, fill=HEX_CYAN, width=2, capstyle=tk.ROUND, joinstyle=tk.ROUND,
            smooth=True, state="hidden"
        )
        self.road_right = self.canvas.create_line(
            0, 0, 0, 0, fill=HEX_CYAN, width=2, capstyle=tk.ROUND, joinstyle=tk.ROUND,
            smooth=True, state="hidden"
        )
        self.road_path = self.canvas.create_line(
            0, 0, 0, 0, fill=HEX_SPINE, width=2, capstyle=tk.ROUND, joinstyle=tk.ROUND,
            smooth=True, state="hidden"
        )

        # Pooled vehicle bounding boxes (no per-car text spam; single sleek CIPO tag pill instead).
        self.boxes = [
            self.canvas.create_rectangle(0, 0, 0, 0, outline=HEX_GREEN, width=1, state="hidden")
            for _ in range(MAX_BOXES)
        ]
        self.cipo_pill_bg = self.canvas.create_rectangle(
            0, 0, 0, 0, fill=HEX_CARD, outline=HEX_AMBER, width=1, state="hidden"
        )
        self.cipo_pill_txt = self.canvas.create_text(
            0, 0, text="", fill=HEX_AMBER, anchor="nw", font=("Segoe UI", 9, "bold"), state="hidden"
        )

        # Compact top-left Tesla-style dark-glass status pill.
        self.hud_bg = self.canvas.create_rectangle(
            0, 0, 0, 0, fill=HEX_CARD, outline=HEX_CYAN, width=1, state="hidden"
        )
        self.hud_dot = self.canvas.create_oval(
            0, 0, 0, 0, fill=HEX_CYAN, outline="", state="hidden"
        )
        self.hud_title = self.canvas.create_text(
            0, 0, text="", fill=HEX_WHITE, anchor="w", font=("Segoe UI", 10, "bold"), state="hidden"
        )
        self.hud_metric = self.canvas.create_text(
            0, 0, text="", fill=HEX_MUTED, anchor="w", font=("Segoe UI", 9), state="hidden"
        )

        # Minimap GPS steering vector, target dot, and optional green `car_yaw` nose tick.
        self.line = self.canvas.create_line(0, 0, 0, 0, fill=HEX_GPS, width=2,
                                            capstyle=tk.ROUND, state="hidden")
        self.dot = self.canvas.create_oval(0, 0, 0, 0, fill=HEX_GPS, outline="#161616",
                                           width=1, state="hidden")
        self.yaw_line = self.canvas.create_line(0, 0, 0, 0, fill=HEX_YAW, width=2,
                                                capstyle=tk.ROUND, state="hidden")

        self.root.update()
        self.hwnd = user32.GetAncestor(self.root.winfo_id(), 2)  # GA_ROOT: top-level window handle

        try:
            # Make the overlay click-through, non-focusable, and hidden from Alt-Tab/taskbar.
            exstyle = user32.GetWindowLongPtrW(self.hwnd, -20)
            # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
            user32.SetWindowLongPtrW(self.hwnd, -20, exstyle | 0x080800A0)

            # Attach chiaki-ng as owner so the overlay stays directly above the game only.
            user32.SetWindowLongPtrW(self.hwnd, -8, game_hwnd)  # GWLP_HWNDPARENT
            if user32.GetWindow(self.hwnd, 4) != game_hwnd:  # GW_OWNER
                raise RuntimeError("Windows could not attach the GPS overlay to chiaki-ng")

            # Exclude this overlay from dxcam/mss screen capture so perception sees raw pixels.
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

    def _accent_for_state(self, hud_state, hud, perception):
        """Pick the sleek accent color matching demo_recorder.py's visual language."""
        st = (hud_state or "").upper()
        if st in ("BRAKE", "STOP_HOLD"):
            return HEX_RED
        if st in ("CAUTION", "MANUAL"):
            return HEX_AMBER
        if st == "ARRIVED":
            return HEX_GREEN
        if st == "ENGAGED":
            return HEX_CYAN
        # Fallback for legacy callers passing only a raw `hud` string.
        raw = (hud or "").upper()
        if "BRAKE" in raw or "STOP_HOLD" in raw:
            return HEX_RED
        if "CAUTION" in raw or "MANUAL" in raw:
            return HEX_AMBER
        if "ARRIVED" in raw:
            return HEX_GREEN
        if perception is not None and perception.cue == "BRAKE":
            return HEX_RED
        if perception is not None and perception.cue == "CAUTION":
            return HEX_AMBER
        return HEX_CYAN

    def update(self, frame_region, player, target, perception=None, hud=None,
               road_path=None, road_rails=None, car_yaw=0.0, hud_metric=None,
               hud_state=None):
        """Redraw GPS marks, 3D road ribbon, non-distracting boxes, and compact status pill."""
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

        # 1. Minimap GPS steering line (starts 9 px outside player arrow so arrow stays readable).
        if player is not None and target is not None:
            px, py = player
            tx, ty = target
            dist = math.hypot(tx - px, ty - py)
            if dist > 10.0:
                sx = px + (tx - px) * (9.0 / dist)
                sy = py + (ty - py) * (9.0 / dist)
                self.canvas.coords(self.line, sx, sy, tx, ty)
                self.canvas.itemconfigure(self.line, state="normal")
            else:
                self.canvas.itemconfigure(self.line, state="hidden")
            self.canvas.coords(self.dot, tx - 5, ty - 5, tx + 5, ty + 5)
            self.canvas.itemconfigure(self.dot, state="normal")
        else:
            self.canvas.itemconfigure(self.line, state="hidden")
            self.canvas.itemconfigure(self.dot, state="hidden")

        # Subtle green car-nose tick on the minimap when chase-camera lag rotates the player arrow.
        if player is not None and abs(car_yaw) >= 8.0:
            px, py = player
            rad = math.radians(car_yaw)
            ax, ay = px + 9.0 * math.sin(rad), py - 9.0 * math.cos(rad)
            bx, by = px + 21.0 * math.sin(rad), py - 21.0 * math.cos(rad)
            self.canvas.coords(self.yaw_line, ax, ay, bx, by)
            self.canvas.itemconfigure(self.yaw_line, state="normal")
        else:
            self.canvas.itemconfigure(self.yaw_line, state="hidden")

        # 2. Clean 3D ground-projected path rails + bright center spine.
        cue = perception.cue if perception is not None else "CLEAR"
        path_color = {"CLEAR": HEX_CYAN, "CAUTION": HEX_AMBER, "BRAKE": HEX_RED}.get(cue, HEX_CYAN)
        has_rails = bool(road_rails and len(road_rails[0]) >= 2 and len(road_rails[1]) >= 2)
        if has_rails:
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
            spine_color = HEX_SPINE if has_rails else path_color
            self.canvas.itemconfigure(self.road_path, fill=spine_color, state="normal")
        else:
            self.canvas.itemconfigure(self.road_path, state="hidden")

        # 3. Vehicle boxes & smart CIPO corridor (zero label clutter during clear cruising).
        used = 0
        cipo_badge_drawn = False
        if perception is not None:
            # Hide the corridor wireframe during CLEAR driving when 3D rails already show the path;
            # surface it automatically on CAUTION/BRAKE or in non-ribbon detect mode.
            show_corridor = (cue in ("CAUTION", "BRAKE")) or (not has_rails)
            if show_corridor and perception.corridor:
                c_col = {
                    "CLEAR": HEX_CYAN, "CAUTION": HEX_AMBER, "BRAKE": HEX_RED
                }.get(cue, HEX_CYAN)
                flat = [coord for pt in perception.corridor for coord in pt]
                self.canvas.coords(self.corridor, *flat)
                self.canvas.itemconfigure(
                    self.corridor, outline=c_col, width=2 if cue == "BRAKE" else 1, state="normal"
                )
            else:
                self.canvas.itemconfigure(self.corridor, state="hidden")

            for obj in perception.objects[:MAX_BOXES]:
                x1, y1, x2, y2 = obj.box
                if obj.is_cipo:
                    color = HEX_RED if cue == "BRAKE" else (HEX_AMBER if cue == "CAUTION" else HEX_CYAN)
                    width = 3 if cue == "BRAKE" else 2
                    if cue in ("CAUTION", "BRAKE"):
                        ttc = f" {obj.ttc_s:.1f}s" if obj.ttc_s is not None else ""
                        tag = f"STOP | CIPO{ttc}" if cue == "BRAKE" else f"LEAD{ttc}"
                        ty = max(6, y1 - 22)
                        self.canvas.coords(self.cipo_pill_txt, x1 + 6, ty + 2)
                        self.canvas.itemconfigure(self.cipo_pill_txt, text=tag, fill=color, state="normal")
                        tb = self.canvas.bbox(self.cipo_pill_txt)
                        if tb:
                            self.canvas.coords(self.cipo_pill_bg, tb[0] - 6, tb[1] - 2, tb[2] + 6, tb[3] + 2)
                            self.canvas.itemconfigure(self.cipo_pill_bg, outline=color, state="normal")
                            cipo_badge_drawn = True
                else:
                    # Thin 1 px outlines keep traffic awareness high without visual noise.
                    color = HEX_PED if obj.cls_name == "person" else HEX_GREEN
                    width = 1
                self.canvas.coords(self.boxes[used], x1, y1, x2, y2)
                self.canvas.itemconfigure(self.boxes[used], outline=color, width=width, state="normal")
                used += 1
        else:
            self.canvas.itemconfigure(self.corridor, state="hidden")

        for i in range(used, MAX_BOXES):
            self.canvas.itemconfigure(self.boxes[i], state="hidden")
        if not cipo_badge_drawn:
            self.canvas.itemconfigure(self.cipo_pill_bg, state="hidden")
            self.canvas.itemconfigure(self.cipo_pill_txt, state="hidden")

        # 4. Compact top-left dark-glass status pill (auto-sized for any Windows DPI scaling).
        if hud:
            accent = self._accent_for_state(hud_state, hud, perception)
            px0, py0 = 14, 12
            self.canvas.coords(self.hud_title, px0 + 26, py0 + 14)
            self.canvas.itemconfigure(self.hud_title, text=hud, fill=HEX_WHITE, state="normal")
            tb = self.canvas.bbox(self.hud_title)
            text_h = (tb[3] - tb[1]) if tb else 16
            ph = max(28, text_h + 10)
            cy = py0 + ph / 2.0
            self.canvas.coords(self.hud_title, px0 + 26, cy)
            self.canvas.coords(self.hud_dot, px0 + 10, cy - 4, px0 + 18, cy + 4)
            self.canvas.itemconfigure(self.hud_dot, fill=accent, state="normal")
            tb = self.canvas.bbox(self.hud_title)
            right_x = (tb[2] if tb else px0 + 140) + 12
            if hud_metric:
                self.canvas.coords(self.hud_metric, right_x, cy)
                self.canvas.itemconfigure(
                    self.hud_metric, text=f"|  {hud_metric}", fill=HEX_MUTED, state="normal"
                )
                mb = self.canvas.bbox(self.hud_metric)
                right_x = (mb[2] if mb else right_x + 70) + 12
            else:
                self.canvas.itemconfigure(self.hud_metric, state="hidden")
            self.canvas.coords(self.hud_bg, px0, py0, right_x, py0 + ph)
            self.canvas.itemconfigure(self.hud_bg, outline=accent, state="normal")
        else:
            for item in (self.hud_bg, self.hud_dot, self.hud_title, self.hud_metric):
                self.canvas.itemconfigure(item, state="hidden")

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
