# GTA 6 driving prototype

External single-player driving experiments for GTA 6 on PS5. The Windows PC
captures the visible chiaki-ng stream and sends input through a virtual
controller for driving tests.

## Setup

Use 64-bit Python 3.13 on Windows. Open the chiaki-ng stream on the primary
monitor and keep its client area unobstructed. The GPS overlay requires
Windows 10 version 2004 or later.

```powershell
python -m venv .venv
$env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = 'true'
.\.venv\Scripts\python.exe -m pip install h5py pygame-ce opencv-python dxcam mss vgamepad
```

Install [ViGEmBus](https://github.com/nefarius/ViGEmBus/releases/tag/v1.22.0)
before running a test that sends controller input.

## Run

```powershell
# Preview the GPS target without sending controller input
.\.venv\Scripts\python.exe drive_test.py route

# Run a four-second GPS steering test on a clear runway
.\.venv\Scripts\python.exe drive_test.py follow

# Measure the time from virtual Options input to a visible menu change
.\.venv\Scripts\python.exe drive_test.py latency --trials 10

# Verify the physical controller and recorder crop
.\.venv\Scripts\python.exe record.py --probe
.\.venv\Scripts\python.exe record.py --check-crop
```

For the runway test, set an in-game waypoint ahead so the cyan GPS route is
visible. **F8** starts the test and **F7** releases the virtual pad. The test
uses the minimap to steer and returns to Manual after four seconds or if it
loses the route. Obstacle detection and stopping at the waypoint are future
work.

In GPS modes, **F12** toggles the in-game marks while **Drive debug** keeps
reading the route. Close **Drive debug** to exit. Use `--no-overlay` for the
standalone preview. The recorder writes each episode to `data/` with **F9**
to start or stop, **F10** to discard, and **F12** to quit.
