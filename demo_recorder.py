"""
demo_recorder.py - Crisp 1280x720 real-time HD demo recorder for GitHub & portfolio showcases.

Renders standardized, Tesla-FSD-inspired anti-aliased overlays onto native 1280x720 game frames
and encodes MP4s at true 1.0x wall-clock speed on a dedicated background thread (zero jank on
the 20 Hz closed-loop controller). Four focused presets isolate each engineering story:

  - `hero`:    Full-screen clean AR view (3D cyan ground ribbon, subtle YOLO boxes, minimal top
               status pill, sleek corner control bars) — ideal for the top-of-README hero video.
  - `cipo`:    Safety guardrail view (progressive curved CIPO trapezoid, box IDs / TTC, brake bar).
  - `modular`: M4 modular perception view (YOLOP green asphalt, orange lanes, 3D ribbon, minimap
               with yellow GPS + green `car_yaw` nose tick).
  - `neural`:  M6 end-to-end neural telemetry view (3D ribbon, subtle CIPO boxes, translucent
               top-right telemetry card with minimap + V3 target vs actual speed + control bars).

Output path: `data/demos/YYYY-MM-DD/HHMMSS_demo_<preset>.mp4`
"""
from datetime import datetime
import math
import os
import queue
import threading
import time

import cv2
import numpy as np

from road import project_ground_ribbon


DEMO_PRESETS = ("hero", "cipo", "modular", "neural")
OUT_W, OUT_H = 1280, 720

# Consistent visual language (BGR) shared across every showcase demo.
COL_CYAN = (255, 220, 60)
COL_CYAN_GLOW = (255, 190, 30)
COL_GREEN = (120, 235, 110)
COL_AMBER = (60, 195, 255)
COL_RED = (70, 75, 255)
COL_WHITE = (242, 245, 248)
COL_MUTED = (165, 172, 182)
COL_CARD = (18, 20, 24)


def _blend_rect(img, x0, y0, x1, y1, color=COL_CARD, alpha=0.72, border=None):
    """Draw a sleek translucent dark glass panel with an optional crisp 1 px border."""
    h, w = img.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)
    if border is not None:
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), border, 1, cv2.LINE_AA)


def _blend_poly(canvas, pts_i32, color, alpha):
    """Alpha-blend a filled polygon strictly inside its tight bounding ROI (avoids full 720p copies)."""
    h, w = canvas.shape[:2]
    x0 = max(0, int(pts_i32[:, 0].min()) - 2)
    y0 = max(0, int(pts_i32[:, 1].min()) - 2)
    x1 = min(w, int(pts_i32[:, 0].max()) + 3)
    y1 = min(h, int(pts_i32[:, 1].max()) + 3)
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    layer = roi.copy()
    shifted = pts_i32.copy()
    shifted[:, 0] -= x0
    shifted[:, 1] -= y0
    cv2.fillPoly(layer, [shifted], color, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, roi)


def _draw_3d_ribbon(canvas, steer, bend_deg, vp, braking=False):
    """Project and alpha-blend a glowing Tesla-style 3D ground path ribbon onto the asphalt."""
    h, w = canvas.shape[:2]
    poly, center, left_pts, right_pts = project_ground_ribbon(
        w, h, steer, bend_deg=bend_deg, chase_cam=True, vp=vp
    )
    if len(poly) < 4:
        return
    col_fill = COL_RED if braking else COL_CYAN_GLOW
    col_edge = (110, 115, 255) if braking else COL_CYAN

    # Translucent filled ribbon on the road plane (ROI-only blend keeps 720p render <2 ms).
    _blend_poly(canvas, np.array(poly, dtype=np.int32), col_fill, 0.24)

    # Crisp glowing left/right rails + bright centerline.
    cv2.polylines(canvas, [np.array(left_pts, dtype=np.int32)], False, col_edge, 2, cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(right_pts, dtype=np.int32)], False, col_edge, 2, cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(center, dtype=np.int32)], False, COL_WHITE, 2, cv2.LINE_AA)


def _draw_yolop_layers(canvas, road_res):
    """Overlay YOLOP drivable asphalt (translucent green) and lane lines (crisp orange)."""
    if road_res is None:
        return
    h, w = canvas.shape[:2]
    if road_res.drivable_mask is not None:
        da = cv2.resize(road_res.drivable_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if np.any(da):
            tint = canvas[da].astype(np.float32)
            tint[:, 1] = np.clip(tint[:, 1] * 0.72 + 210.0 * 0.28, 0, 255)
            tint[:, 0] *= 0.80
            tint[:, 2] *= 0.80
            canvas[da] = tint.astype(np.uint8)
    if road_res.lane_mask is not None:
        ll = cv2.resize(road_res.lane_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if np.any(ll):
            canvas[ll] = (40, 165, 255)  # vivid crisp orange lane lines


def _draw_yolo_boxes(canvas, perc, src_w, src_h, show_corridor=False, show_labels=False):
    """Draw anti-aliased vehicle/pedestrian boxes and optional progressive CIPO corridor."""
    if perc is None:
        return
    h, w = canvas.shape[:2]
    sx, sy = w / max(1, src_w), h / max(1, src_h)

    if show_corridor and perc.corridor:
        pts = np.array([(round(x * sx), round(y * sy)) for x, y in perc.corridor], dtype=np.int32)
        c_col = COL_RED if perc.cue == "BRAKE" else (COL_AMBER if perc.cue == "CAUTION" else COL_CYAN)
        _blend_poly(canvas, pts, c_col, 0.14 if perc.cue == "CLEAR" else 0.22)
        cv2.polylines(canvas, [pts], True, c_col, 2, cv2.LINE_AA)

    for obj in perc.objects:
        x1 = round(obj.box[0] * sx)
        y1 = round(obj.box[1] * sy)
        x2 = round(obj.box[2] * sx)
        y2 = round(obj.box[3] * sy)
        if obj.is_cipo:
            col = COL_RED if perc.cue == "BRAKE" else (COL_AMBER if perc.cue == "CAUTION" else COL_CYAN)
            thick = 3
        elif obj.cls_name == "person":
            col = (210, 125, 235)
            thick = 1
        else:
            col = COL_GREEN
            thick = 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)

        # Highlight active CIPO with a crisp pill tag (and optional ID/TTC in `cipo` preset).
        if obj.is_cipo and (perc.cue in ("CAUTION", "BRAKE") or show_labels):
            parts = [f"CIPO #{obj.track_id}" if show_labels else ("STOP | CIPO" if perc.cue == "BRAKE" else "LEAD")]
            if show_labels and obj.ttc_s is not None:
                parts.append(f"TTC {obj.ttc_s:.1f}s")
            elif show_labels:
                parts.append(f"y={obj.box[3] / max(1, src_h):.2f}")
            tag = "  ".join(parts)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty0 = max(4, y1 - th - 10)
            _blend_rect(canvas, x1, ty0, x1 + tw + 12, ty0 + th + 8, color=COL_CARD, alpha=0.80, border=col)
            cv2.putText(canvas, tag, (x1 + 6, ty0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)


def _draw_minimap_inset(canvas, mm_rgb, info, x0, y0, mw=240, mh=135):
    """Draw a zoomed unobstructed minimap inset with yellow GPS target and green car_yaw tick."""
    if mm_rgb is None or mm_rgb.size == 0:
        return
    mm_bgr = cv2.cvtColor(cv2.resize(mm_rgb, (mw, mh), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
    if info is not None and info.player is not None:
        oh, ow = mm_rgb.shape[:2]
        sx, sy = mw / max(1, ow), mh / max(1, oh)
        px, py = round(info.player[0] * sx), round(info.player[1] * sy)
        if info.target is not None:
            tx, ty = round(info.target[0] * sx), round(info.target[1] * sy)
            cv2.line(mm_bgr, (px, py), (tx, ty), (0, 225, 255), 3, cv2.LINE_AA)
            cv2.circle(mm_bgr, (tx, ty), 5, (0, 225, 255), -1, cv2.LINE_AA)
        if abs(info.car_yaw) >= 6.0:
            rad = math.radians(info.car_yaw)
            yx = round(px + math.sin(rad) * 26)
            yy = round(py - math.cos(rad) * 26)
            cv2.line(mm_bgr, (px, py), (yx, yy), (70, 255, 100), 3, cv2.LINE_AA)
    canvas[y0:y0 + mh, x0:x0 + mw] = mm_bgr
    cv2.rectangle(canvas, (x0, y0), (x0 + mw - 1, y0 + mh - 1), (80, 90, 105), 1, cv2.LINE_AA)


def _draw_cockpit_cluster(canvas, speed_kmh, target_speed, steer, throttle, brake, braking=False):
    """Draw a unified Tesla/EV-style digital speedometer arc + live Steer/Gas/Brake cockpit card."""
    card_w, card_h = 376, 118
    x0 = OUT_W - card_w - 20
    y0 = OUT_H - card_h - 18
    border_col = COL_RED if braking else (75, 84, 98)
    _blend_rect(canvas, x0, y0, x0 + card_w, y0 + card_h, alpha=0.80, border=border_col)

    # --- Left half: 270-deg OLED digital speedometer arc (0..120 km/h) ---
    cx, cy = x0 + 76, y0 + 62
    r = 45
    max_spd = 120.0
    a_start, a_span = 135.0, 270.0  # 7:30 o'clock clockwise over top to 4:30 o'clock

    # Background arc track
    cv2.ellipse(canvas, (cx, cy), (r, r), 0.0, a_start, a_start + a_span, (48, 54, 64), 6, cv2.LINE_AA)

    # Subtle outer tick marks every 20 km/h (major ticks at 0, 40, 80, 120)
    for k in range(7):
        ang = math.radians(a_start + (k / 6.0) * a_span)
        r_in = r - (8 if k % 2 == 0 else 5)
        r_out = r + 3
        p0 = (int(round(cx + math.cos(ang) * r_in)), int(round(cy + math.sin(ang) * r_in)))
        p1 = (int(round(cx + math.cos(ang) * r_out)), int(round(cy + math.sin(ang) * r_out)))
        cv2.line(canvas, p0, p1, (105, 115, 130) if k % 2 == 0 else (72, 80, 92), 1, cv2.LINE_AA)

    # Glowing live speed sweep arc (cyan cruising -> amber fast -> red hard braking)
    spd_clamped = float(np.clip(speed_kmh, 0.0, max_spd))
    frac = spd_clamped / max_spd
    if braking:
        arc_col = COL_RED
    elif spd_clamped >= 75.0:
        arc_col = COL_AMBER
    else:
        arc_col = COL_CYAN

    if frac > 0.008:
        a_end = a_start + frac * a_span
        # ROI-only halo blend around the 112x112 dial patch (avoids full 1280x720 frame copy).
        pad = r + 10
        gx0, gy0 = max(0, cx - pad), max(0, cy - pad)
        gx1, gy1 = min(OUT_W, cx + pad + 1), min(OUT_H, cy + pad + 1)
        roi = canvas[gy0:gy1, gx0:gx1]
        glow = roi.copy()
        cv2.ellipse(glow, (cx - gx0, cy - gy0), (r, r), 0.0, a_start, a_end, arc_col, 10, cv2.LINE_AA)
        cv2.addWeighted(glow, 0.28, roi, 0.72, 0.0, roi)
        cv2.ellipse(canvas, (cx, cy), (r, r), 0.0, a_start, a_end, arc_col, 4, cv2.LINE_AA)
        # Bright tip dot at the leading edge of the speed arc
        tip_rad = math.radians(a_end)
        tx = int(round(cx + math.cos(tip_rad) * r))
        ty = int(round(cy + math.sin(tip_rad) * r))
        cv2.circle(canvas, (tx, ty), 3, COL_WHITE, -1, cv2.LINE_AA)

    # Cruise / Neural target-speed pip right on the arc rim
    if target_speed is not None and target_speed >= 1.0:
        t_frac = float(np.clip(target_speed, 0.0, max_spd)) / max_spd
        t_rad = math.radians(a_start + t_frac * a_span)
        px = int(round(cx + math.cos(t_rad) * (r + 1)))
        py = int(round(cy + math.sin(t_rad) * (r + 1)))
        cv2.circle(canvas, (px, py), 4, COL_GREEN, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 4, COL_CARD, 1, cv2.LINE_AA)

    # Bold centered digital speed digits + KM/H + optional TGT readout in bottom arc gap
    spd_txt = f"{int(round(spd_clamped)):d}"
    (dw, dh), _ = cv2.getTextSize(spd_txt, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2)
    cv2.putText(canvas, spd_txt, (cx - dw // 2, cy + dh // 2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, COL_WHITE, 2, cv2.LINE_AA)
    (uw, _), _ = cv2.getTextSize("KM/H", cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
    cv2.putText(canvas, "KM/H", (cx - uw // 2, cy + 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_MUTED, 1, cv2.LINE_AA)
    if target_speed is not None:
        tgt_txt = f"TGT {int(round(max(0.0, target_speed))):d}"
        (tw, _), _ = cv2.getTextSize(tgt_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        t_col = COL_RED if (braking or target_speed < 5.0) else COL_GREEN
        cv2.putText(canvas, tgt_txt, (cx - tw // 2, y0 + card_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, t_col, 1, cv2.LINE_AA)

    # Crisp vertical divider between speedometer dial and live control bars
    div_x = x0 + 148
    cv2.line(canvas, (div_x, y0 + 14), (div_x, y0 + card_h - 14), (62, 68, 80), 1)

    # --- Right half: sleek horizontal bars for Steer (-1..+1), Gas (0..1), Brake (0..1) ---
    lx = div_x + 12
    bx0, bx1 = lx + 48, x0 + card_w - 14
    bw = bx1 - bx0
    lbl_col = (218, 224, 232)

    # Steer bar (centered)
    sy_c = y0 + 28
    cv2.putText(canvas, "STEER", (lx, sy_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.39, lbl_col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx0, sy_c - 6), (bx1, sy_c + 6), (48, 54, 64), -1)
    mid = (bx0 + bx1) // 2
    sx = int(round(mid + np.clip(steer, -1.0, 1.0) * (bw * 0.5)))
    cv2.rectangle(canvas, (min(mid, sx), sy_c - 6), (max(mid, sx), sy_c + 6), COL_CYAN, -1)
    cv2.line(canvas, (mid, sy_c - 8), (mid, sy_c + 8), COL_WHITE, 1)

    # Throttle bar
    ty_c = y0 + 60
    cv2.putText(canvas, "GAS", (lx, ty_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.39, lbl_col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx0, ty_c - 6), (bx1, ty_c + 6), (48, 54, 64), -1)
    gx = bx0 + int(round(np.clip(throttle, 0.0, 1.0) * bw))
    if gx > bx0:
        cv2.rectangle(canvas, (bx0, ty_c - 6), (gx, ty_c + 6), COL_GREEN, -1)

    # Brake bar
    by_c = y0 + 92
    cv2.putText(canvas, "BRAKE", (lx, by_c + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.39, lbl_col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bx0, by_c - 6), (bx1, by_c + 6), (48, 54, 64), -1)
    kx = bx0 + int(round(np.clip(brake, 0.0, 1.0) * bw))
    if kx > bx0:
        cv2.rectangle(canvas, (bx0, by_c - 6), (kx, by_c + 6), COL_RED, -1)


def render_demo_frame(frame_rgb, preset="hero", *, mm_rgb=None, info=None, perc=None,
                      road_res=None, cmd=None, pol_res=None, engaged=False,
                      mode_label="NEURAL V3", override_banner=None):
    """Compose one crisp 1280x720 BGR showcase frame for the requested demo preset."""
    src_h, src_w = frame_rgb.shape[:2]
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    if (src_w, src_h) != (OUT_W, OUT_H):
        canvas = cv2.resize(bgr, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
    else:
        canvas = bgr  # cvtColor already allocated a fresh BGR buffer

    steer = cmd.steer if cmd is not None else 0.0
    thr = cmd.throttle if cmd is not None else 0.0
    brk = cmd.brake if cmd is not None else 0.0
    state = cmd.state if cmd is not None else "MANUAL"
    spd = perc.speed if perc is not None else 0.0
    bend = info.bend if info is not None else 0.0
    vp = road_res.vp if road_res is not None else None
    is_stop = (state == "STOP_HOLD") or (perc is not None and perc.cue == "BRAKE")

    # 1. Preset-specific road overlays (each preset isolates ONE clean engineering layer).
    if preset == "modular":
        _draw_yolop_layers(canvas, road_res)
        _draw_3d_ribbon(canvas, steer, bend, vp=vp, braking=is_stop)
        _draw_yolo_boxes(canvas, perc, src_w, src_h, show_corridor=False, show_labels=False)
    elif preset == "cipo":
        _draw_yolo_boxes(canvas, perc, src_w, src_h, show_corridor=True, show_labels=True)
    else:  # "hero" or "neural"
        _draw_3d_ribbon(canvas, steer, bend, vp=vp, braking=is_stop)
        _draw_yolo_boxes(canvas, perc, src_w, src_h, show_corridor=False, show_labels=False)

    # 2. Top-left minimal Tesla-style status pill (pure ASCII for razor-sharp OpenCV text).
    if override_banner:
        dot_col = COL_AMBER
        status_txt = override_banner
    elif state == "ARRIVED":
        dot_col = COL_GREEN
        status_txt = "WAYPOINT ARRIVED"
    elif not engaged:
        dot_col = COL_AMBER
        status_txt = f"MANUAL SHADOW  |  {mode_label}"
    elif state == "STOP_HOLD":
        dot_col = COL_RED
        status_txt = "FSD STOP_HOLD  |  CIPO GUARDRAIL"
    else:
        dot_col = COL_CYAN
        status_txt = f"FSD ENGAGED  |  {mode_label}"

    gpu_ms = (perc.infer_ms if perc else 0.0) + (pol_res.infer_ms if pol_res else (road_res.infer_ms if road_res else 0.0))
    metrics_txt = f"{gpu_ms:.0f} ms FP16"

    (sw, _), _ = cv2.getTextSize(status_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
    m_full = f"|  {metrics_txt}"
    (mw, _), _ = cv2.getTextSize(m_full, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    pill_w = max(290, 54 + sw + 16 + mw + 18 - 20)
    _blend_rect(canvas, 20, 18, 20 + pill_w, 60, alpha=0.78, border=dot_col)
    cv2.circle(canvas, (38, 39), 6, dot_col, -1, cv2.LINE_AA)
    cv2.putText(canvas, status_txt, (54, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, m_full, (54 + sw + 16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COL_MUTED, 1, cv2.LINE_AA)

    # 3. Preset-specific right-side telemetry card (height adapts cleanly to active lines).
    if preset in ("modular", "neural"):
        lines = []
        if info is not None and info.heading is not None:
            yaw_s = f"  yaw {info.car_yaw:+.0f}d" if abs(info.car_yaw) >= 6.0 else ""
            lines.append((f"GPS {info.heading:+.0f}d  b{info.bend:+.0f}d{yaw_s}", COL_WHITE))
        else:
            lines.append(("GPS: --", COL_MUTED))
        if preset == "modular" and road_res is not None:
            l_tag = "2L LOCK" if road_res.dual_edge else ("1L" if road_res.lane_offset is not None else "--")
            lines.append((f"YOLOP: {l_tag}  da={road_res.drivable_ratio:.0%}", COL_GREEN))
        elif preset == "neural":
            tgt_s = f"{pol_res.target_speed:.0f}" if (pol_res and pol_res.target_speed is not None) else "--"
            lines.append((f"Target: {tgt_s} km/h  |  VO: {spd:.0f} km/h", COL_CYAN))
            cue_txt = perc.cue if perc is not None else "CLEAR"
            cue_col = COL_RED if cue_txt == "BRAKE" else (COL_AMBER if cue_txt == "CAUTION" else COL_GREEN)
            lines.append((f"Guardrail: {cue_txt}  ({state})", cue_col))

        card_w = 264
        cx0 = OUT_W - card_w - 20
        card_h = 155 + 22 * len(lines) + 12
        _blend_rect(canvas, cx0, 18, cx0 + card_w, 18 + card_h, alpha=0.78, border=(75, 84, 98))
        _draw_minimap_inset(canvas, mm_rgb, info, cx0 + 12, 30, mw=240, mh=135)
        ty = 188
        for txt, col in lines:
            cv2.putText(canvas, txt, (cx0 + 14, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            ty += 22

    # Bottom-right unified OLED digital speedometer + live control bars (shared across all presets).
    tgt_spd = pol_res.target_speed if (pol_res is not None and pol_res.target_speed is not None) else (
        cmd.target_speed if cmd is not None else None
    )
    _draw_cockpit_cluster(canvas, spd, tgt_spd, steer, thr, brk, braking=is_stop)
    return canvas


class DemoRecorder:
    """Background 1280x720 MP4 recorder paced to true 1.0x wall-clock time."""

    def __init__(self, preset="hero", fps=20.0, out_root=os.path.join("data", "demos")):
        """Open a dated 720p MP4 path and start the non-blocking background encoding thread."""
        now_dt = datetime.now()
        day_dir = os.path.join(out_root, now_dt.strftime("%Y-%m-%d"))
        os.makedirs(day_dir, exist_ok=True)
        fname = f"{now_dt.strftime('%H%M%S')}_demo_{preset}.mp4"
        self.out_path = os.path.join(day_dir, fname)
        self.preset = preset
        self.fps = float(fps)
        self._queue: queue.Queue = queue.Queue(maxsize=48)
        self._closed = False
        self.frames_written = 0
        self.frames_dropped = 0
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print(f"[DEMO REC] 1280x720 ({preset}) -> {self.out_path}")

    def push(self, canvas_bgr, timestamp=None):
        """Queue one rendered 720p BGR frame with its wall-clock timestamp (non-blocking)."""
        if self._closed:
            return
        t = time.perf_counter() if timestamp is None else float(timestamp)
        try:
            self._queue.put_nowait((t, canvas_bgr))
        except queue.Full:
            self.frames_dropped += 1

    def _worker(self):
        """Encode frames at exact 1.0x wall-clock pacing so playback never looks sped up."""
        writer = cv2.VideoWriter(self.out_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (OUT_W, OUT_H))
        t_start = None
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                t_now, frame = item
                if t_start is None:
                    t_start = t_now
                # Write enough copies (typically 1-2) to match exact elapsed wall-clock seconds.
                target_count = max(self.frames_written + 1, int(round((t_now - t_start) * self.fps)) + 1)
                repeats = min(4, max(1, target_count - self.frames_written))
                for _ in range(repeats):
                    writer.write(frame)
                    self.frames_written += 1
        finally:
            writer.release()

    def close(self):
        """Flush queued frames and finalize the 720p MP4 cleanly."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=20.0)
        dur = self.frames_written / max(1.0, self.fps)
        drop_txt = f" ({self.frames_dropped} dropped)" if self.frames_dropped else ""
        print(f"[DEMO SAVED] {dur:.1f}s ({self.frames_written} fr){drop_txt} -> {self.out_path}")
