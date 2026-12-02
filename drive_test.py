"""
drive_test.py  (Phase 1: virtual controller, kill switch, latency)

Creates a virtual Xbox 360 pad (ViGEmBus) that chiaki-ng forwards to the PS5.

Modes:
  python drive_test.py drive      scripted drive: forward, left, right, brake
  python drive_test.py throttle   one second of full throttle, then release
  python drive_test.py route      inspect the minimap without sending controller input
  python drive_test.py follow     four-second clear-runway GPS steering test
  python drive_test.py latency    presses OPTIONS (pause menu) and times how long
                                  until the chiaki-ng window changes

Global hotkeys (work while chiaki-ng has focus):
  F8   engage (starts the test)
  F7   KILL: neutral + release the virtual pad immediately
  F12  quit

Safety: a watchdog thread releases the pad if no command arrives for
WATCHDOG_S while engaged (e.g. the main loop stalls or crashes).

Run latency mode on foot or parked, in a quiet spot, with the pause menu closed.
"""
import argparse
import math
import threading
import time

import cv2
import numpy as np
from capture import Grabber, client_region, find_window, key_down, pressed

ENGAGE_KEY, KILL_KEY, QUIT_KEY = 0x77, 0x76, 0x7B  # F8, F7, F12
WATCHDOG_S = 0.3
HZ = 20
DIFF_THRESHOLD = 20  # mean abs gray diff (0-255) that counts as "screen changed"
DEBUG_TITLE = "Drive debug"
FOLLOW_SECONDS = 4.0

# seconds, steer (-1 left .. 1 right), brake (0..1)
SCRIPT = [
    (2.0, 0.0, 0.0),
    (1.5, -0.5, 0.0),
    (1.5, 0.5, 0.0),
    (2.0, 0.0, 0.8),
]

pad = None
vg = None
lock = threading.Lock()
engaged = False
quit_flag = False
last_cmd = 0.0


def send(steer=0.0, throttle=0.0, brake=0.0, options=False):
    """Push one command to the virtual pad. Returns False if not engaged."""
    global last_cmd
    with lock:
        if not engaged:
            return False
        pad.left_joystick_float(steer, 0.0)
        pad.right_trigger_float(throttle)  # R2 = gas
        pad.left_trigger_float(brake)      # L2 = brake
        if options:
            pad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_START)
        else:
            pad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_START)
        pad.update()
        last_cmd = time.perf_counter()
        return True


def release(reason):
    global engaged
    with lock:
        was_engaged = engaged
        engaged = False
        pad.reset()
        pad.update()
    if was_engaged:
        print(f"\n[RELEASED] {reason}")


def handle_hotkey(vk, overlay=None):
    global engaged, quit_flag, last_cmd
    if vk == KILL_KEY:
        release("kill switch (F7)")
    elif vk == QUIT_KEY:
        if overlay is not None:
            overlay.toggle()
            return
        release("quit (F12)")
        quit_flag = True
    elif vk == ENGAGE_KEY:
        with lock:
            if engaged or quit_flag:
                return
            engaged = True
            last_cmd = time.perf_counter()
        print("[ENGAGED]")


def watcher(overlay=None):
    """Hotkeys + watchdog, independent of the main loop."""
    while not quit_flag:
        for vk in (ENGAGE_KEY, KILL_KEY, QUIT_KEY):
            if pressed(vk):
                handle_hotkey(vk, overlay)
        if engaged and time.perf_counter() - last_cmd > WATCHDOG_S:
            release(f"watchdog: no command for {WATCHDOG_S * 1000:.0f} ms")
        time.sleep(0.005)


def small_gray(frame):
    return cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_RGB2GRAY)


def hold(seconds, **cmd):
    """Keep sending cmd at HZ for `seconds` (feeds the watchdog). False if killed."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if not send(**cmd):
            return False
        time.sleep(1 / HZ)
    return True


def stats(name, xs):
    if xs:
        a = np.array(xs)
        print(f"{name}: median {np.median(a):.1f} ms, min {a.min():.1f}, "
              f"p90 {np.percentile(a, 90):.1f}, max {a.max():.1f}  (n={len(a)})")


def minimap_bounds(frame):
    height, width = frame.shape[:2]
    return (round(0.025 * width), round(0.80 * height),
            round(0.20 * width), round(0.98 * height))


def minimap_crop(frame):
    left, top, right, bottom = minimap_bounds(frame)
    return frame[top:bottom, left:right]


def route_target(minimap):
    """Find a point ahead on the cyan route in the current HUD layout."""
    height, width = minimap.shape[:2]
    player = (round(width * 0.5), round(height * 0.78))
    hsv = cv2.cvtColor(minimap, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (78, 95, 125), (103, 255, 255))
    mask[:round(height * 0.27)] = 0
    mask[round(height * 0.73):] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return player, None, None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[component, cv2.CC_STAT_HEIGHT] < height * 0.10:
        return player, None, None
    ys, xs = np.nonzero(labels == component)
    target_y = int(np.clip(height * 0.48, ys.min(), ys.max()))
    target_x = round(float(np.median(xs[ys == target_y])))
    angle = math.degrees(math.atan2(target_x - player[0], player[1] - target_y))
    return player, (target_x, target_y), angle


def show_debug(frame, capture_ms=None, loop_ms=None, route=False, follow=False,
               overlay=None, frame_region=None):
    if frame is None:
        preview = np.zeros((270, 480, 3), dtype=np.uint8)
    else:
        height, width = frame.shape[:2]
        preview = cv2.resize(frame, (480, max(1, round(height * 480 / width))),
                             interpolation=cv2.INTER_AREA)
        preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
    mode = "ENGAGED" if engaged else "MANUAL"
    overlay_player, overlay_target = None, None
    if capture_ms is None:
        detail = "Waiting for F8" if frame is not None else "Waiting for capture"
    else:
        detail = f"Capture {capture_ms:.1f} ms  |  PC loop {loop_ms:.1f} ms"
    if route:
        detail = "Waiting for capture"
        if frame is not None:
            minimap = minimap_crop(frame)
            player, target, angle = route_target(minimap)
            marked = minimap.copy()
            if target is None:
                detail = "GPS route not detected"
            else:
                detail = f"GPS heading {angle:+.0f} deg"
                if follow and not engaged:
                    detail = f"GPS heading {angle:+.0f} deg  |  F8 to start"
                cv2.line(marked, player, target, (255, 210, 60), 2, cv2.LINE_AA)
                cv2.circle(marked, target, 5, (255, 210, 60), -1, cv2.LINE_AA)
                left, top, _, _ = minimap_bounds(frame)
                overlay_player = (left + player[0], top + player[1])
                overlay_target = (left + target[0], top + target[1])
            inset = cv2.cvtColor(cv2.resize(marked, (224, 126), interpolation=cv2.INTER_LINEAR),
                                 cv2.COLOR_RGB2BGR)
            if preview.shape[0] < 180:
                preview = cv2.copyMakeBorder(preview, 0, 180 - preview.shape[0], 0, 0,
                                             cv2.BORDER_CONSTANT)
            preview[54:180, 250:474] = inset
    cv2.rectangle(preview, (0, 0), (preview.shape[1], 51), (20, 20, 20), -1)
    cv2.putText(preview, mode, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (130, 235, 150) if engaged else (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(preview, detail, (10, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imshow(DEBUG_TITLE, preview)
    if overlay is not None:
        overlay.update(frame_region, overlay_player, overlay_target)
    key = cv2.waitKeyEx(1)
    vk = key >> 16  # OpenCV Win32 puts function-key virtual codes in the high word.
    if vk == QUIT_KEY and overlay is not None:
        if not key_down(vk):  # The global poll handles physical presses that are still down.
            overlay.toggle()
    elif (not route or follow) and key >= 0:
        handle_hotkey(vk, overlay)
    return key


def debug_frame(cam, hwnd, fresh=False):
    left, top, right, bottom = client_region(hwnd)
    if right <= left or bottom <= top:
        return None
    region = (left, top, right, bottom)
    return cam.grab_new(region) if fresh else cam.grab(region)


def debug_visible():
    try:
        return cv2.getWindowProperty(DEBUG_TITLE, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def route_preview(cam, hwnd, overlay):
    print("GPS preview in Manual. F12 toggles the overlay." if overlay is not None
          else "GPS preview in Manual. F12 to close.")
    while True:
        if pressed(QUIT_KEY):
            if overlay is None:
                break
            overlay.toggle()
        key = show_debug(debug_frame(cam, hwnd), route=True, overlay=overlay, frame_region=cam.region)
        if not debug_visible() or (overlay is None and key == (QUIT_KEY << 16)):
            break
        time.sleep(1 / HZ)


def follow_test(cam, hwnd, overlay=None):
    global quit_flag
    start = time.perf_counter()
    headings = []
    print(f"Runway GPS test: {FOLLOW_SECONDS:.0f} seconds, F7 to release")
    while engaged and (tick := time.perf_counter()) - start < FOLLOW_SECONDS:
        frame = debug_frame(cam, hwnd, fresh=True)
        if frame is not None:
            _, _, heading = route_target(minimap_crop(frame))
            if heading is None or abs(heading) > 45:
                release("GPS route missing or outside the runway test range")
                break
            steer = max(-0.35, min(0.35, heading * 0.014))
            throttle = 0.75 if (tick - start) % 1.0 < 0.55 else 0.0
            if not send(steer=steer, throttle=throttle):
                break
            headings.append(heading)
            show_debug(frame, route=True, follow=True, overlay=overlay, frame_region=cam.region)
            if not debug_visible():
                quit_flag = True
                break
        time.sleep(max(0.0, 1 / HZ - (time.perf_counter() - tick)))
    if headings:
        print(f"GPS: {len(headings)} updates, first {headings[0]:+.0f} deg, "
              f"last {headings[-1]:+.0f} deg")


def drive_test(cam, skip_brake=False, throttle=0.5, debug_hwnd=None):
    cap_ms, loop_ms = [], []
    steps = SCRIPT[:-1] if skip_brake else SCRIPT
    for secs, steer, brk in steps:
        thr = 0.0 if brk else throttle
        print(f"steer {steer:+.1f}  throttle {thr:.2f}  brake {brk:.1f}  for {secs}s")
        end = time.perf_counter() + secs
        while time.perf_counter() < end:
            t0 = time.perf_counter()
            frame = debug_frame(cam, debug_hwnd) if debug_hwnd else cam.grab_new()
            t1 = time.perf_counter()
            if not send(steer, thr, brk):
                stats("capture", cap_ms)
                stats("PC loop", loop_ms)
                return
            t2 = time.perf_counter()
            cap_ms.append((t1 - t0) * 1000)
            loop_ms.append((t2 - t0) * 1000)
            if debug_hwnd:
                show_debug(frame, cap_ms[-1], loop_ms[-1])
            time.sleep(max(0.0, 1 / HZ - (time.perf_counter() - t0)))
    stats("capture", cap_ms)
    stats("PC loop", loop_ms)


def latency_test(cam, trials):
    results = []
    for i in range(trials):
        if not hold(1.5):
            break
        ref = None
        while ref is None:
            if not send():
                break
            ref = cam.grab_new()
        if ref is None:
            break
        ref = small_gray(ref)

        t0 = time.perf_counter()
        lat, max_d = None, 0.0
        while time.perf_counter() - t0 < 2.0:
            if not send(options=time.perf_counter() - t0 < 0.1):  # tap OPTIONS for 100 ms
                break
            frame = cam.grab_new()
            if frame is None:  # no new frame yet
                time.sleep(0.001)
                continue
            d = float(np.mean(cv2.absdiff(small_gray(frame), ref)))
            max_d = max(max_d, d)
            if d > DIFF_THRESHOLD:
                lat = (time.perf_counter() - t0) * 1000
                break
        if not engaged:
            break
        if lat is None:
            print(f"trial {i + 1}: no change detected (max diff {max_d:.1f})")
        else:
            results.append(lat)
            print(f"trial {i + 1}: {lat:.0f} ms (diff {max_d:.1f})")

        # close the pause menu again
        if not (hold(1.0) and hold(0.1, options=True) and hold(0.5)):
            break
    stats("end-to-end (input -> visible change)", results)


def main():
    global pad, quit_flag, vg
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["drive", "throttle", "latency", "route", "follow"])
    ap.add_argument("--no-brake", action="store_true", help="skip the final L2 hold in drive mode")
    ap.add_argument("--drive-throttle", type=float, default=0.5,
                    help="RT level from 0 to 1 in drive mode (default 0.5)")
    ap.add_argument("--debug", action="store_true", help="show a separate capture preview in drive mode")
    ap.add_argument("--no-overlay", action="store_true", help="only show Drive debug in route and follow modes")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--window", default="chiaki", help="substring of the stream window title")
    args = ap.parse_args()
    if not 0.0 <= args.drive_throttle <= 1.0:
        ap.error("--drive-throttle must be between 0 and 1")
    if args.debug and args.mode != "drive":
        ap.error("--debug is only available in drive mode")

    hwnd, title = find_window(args.window)
    region = client_region(hwnd)
    print(f"Window: {title!r}  region {region}")
    cam = Grabber(region)

    follow = args.mode == "follow"
    route = args.mode == "route"
    preview = args.debug or follow or route
    overlay = None
    if (follow or route) and not args.no_overlay:
        try:
            from gps_overlay import GpsOverlay
            overlay = GpsOverlay(hwnd)
        except (ImportError, OSError, RuntimeError) as error:
            print(f"GPS overlay unavailable ({error}); using Drive debug")
    try:
        if route:
            route_preview(cam, hwnd, overlay)
            return

        import vgamepad as vg

        pad = vg.VX360Gamepad()
        key_watcher = threading.Thread(target=watcher, args=(overlay,), daemon=True)
        key_watcher.start()
        print(f"Virtual pad ready. F8 engage | F7 release | F12 {'toggle overlay' if overlay else 'quit'}")
        while not engaged and not quit_flag:
            if preview:
                show_debug(debug_frame(cam, hwnd), route=follow, follow=follow,
                           overlay=overlay, frame_region=cam.region)
                if follow and not debug_visible():
                    return
            time.sleep(0.05)
        if quit_flag:
            return
        if args.mode == "drive":
            drive_test(cam, skip_brake=args.no_brake, throttle=args.drive_throttle,
                       debug_hwnd=hwnd if args.debug else None)
        elif follow:
            follow_test(cam, hwnd, overlay)
            if not quit_flag:
                release("test finished")
                quit_flag = True
                key_watcher.join()
                pad = None
                route_preview(cam, hwnd, overlay)
        elif args.mode == "throttle":
            print("Virtual RT/R2 at 100% for 1 second")
            hold(1.0, throttle=1.0)
        else:
            latency_test(cam, args.trials)
    finally:
        if pad is not None:
            release("test finished")
        quit_flag = True
        if overlay is not None:
            overlay.close()
        if preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
