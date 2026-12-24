"""
policy.py - Milestone 6: Compact navigation-conditioned end-to-end driving policy (PyTorch FP16).

Architecture (NavDrivingPolicy, ~1.5M params, ~3-5 ms FP16 on GTX 1660 Super):
  - Branch A (Road):    Pretrained MobileNetV3-Small adapted to 3 stacked RGB frames (9 ch, 144x256)
                        spaced over 0.30 s (offsets -6, -3, 0 at 20 Hz) so it sees speed & momentum.
  - Branch B (Minimap): Compact 4-layer CNN with (2x3) spatial pooling so left/right route geometry
                        on the 160x96 minimap is preserved (global 1x1 pooling would erase direction).
  - Branch C (GPS):     Tiny MLP encoding [heading, bend, car_yaw, sin(h), cos(h), gps_valid].
  - Fusion Head:        Predicts an action chunk over HORIZON=3 steps (t+0.0s, t+0.2s, t+0.4s) of
                        [steer (-1..+1), throttle (0..1), brake (0..1)] for smooth trajectory planning.

Also provides `NeuralPolicyRunner` for live 20 Hz inference inside `drive_test.py --policy`,
pairing seamlessly with YOLO11n + progressive CIPO as the emergency-braking safety guardrail.
"""
from collections import deque
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


# Frame-history offsets (in 20 Hz ticks) and future action-chunk horizons (in 20 Hz ticks).
HISTORY_OFFSETS = (-6, -3, 0)       # t-0.30s, t-0.15s, t+0.00s
FUTURE_OFFSETS = (0, 4, 8)          # t+0.00s, t+0.20s, t+0.40s
NUM_HISTORY = len(HISTORY_OFFSETS)
NUM_HORIZON = len(FUTURE_OFFSETS)

# Standard ImageNet RGB normalization (applied per frame for the pretrained road encoder).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Bottom-left minimap mask inside the 256x144 road crop (y >= 110, x <= 56) so shift augmentation
# never drags a static HUD box sideways and Branch A focuses strictly on road & traffic pixels.
ROAD_MM_MASK_Y = 110
ROAD_MM_MASK_X = 56


# Road speed normalization scale (km/h) for V3 speed-conditioned input & target-speed head.
SPEED_NORM_KMH = 80.0
MAX_TARGET_SPEED_KMH = 112.0


@dataclass
class PolicyResult:
    """Output of one live 20 Hz neural policy inference tick."""
    steer: float                      # predicted left stick X (-1 left .. +1 right)
    throttle: float                   # predicted R2 gas (0..1)
    brake: float                      # predicted L2 brake (0..1)
    future_steers: tuple[float, ...]  # action chunk steer predictions at t+0.0s, +0.2s, +0.4s
    infer_ms: float                   # GPU forward-pass latency in milliseconds
    target_speed: float | None = None # V3 learned desired speed in km/h (None for V1/V2)


def encode_gps_vector(heading_deg, bend_deg, car_yaw_deg, speed_kmh=None):
    """Convert raw [heading, bend, car_yaw] (+ optional speed_kmh) into a bounded float32 vector.

    Returns 6-D for V1/V2 (`speed_kmh is None`) or 7-D for V3 (`speed_kmh` provided).
    """
    valid = (heading_deg is not None) and np.isfinite(heading_deg)
    h = float(np.clip(heading_deg, -120.0, 120.0)) if valid else 0.0
    b = float(np.clip(bend_deg, -120.0, 120.0)) if (bend_deg is not None and np.isfinite(bend_deg)) else 0.0
    y = float(np.clip(car_yaw_deg, -75.0, 75.0)) if (car_yaw_deg is not None and np.isfinite(car_yaw_deg)) else 0.0
    rad = math.radians(h)
    vec = [
        h / 90.0,
        b / 90.0,
        y / 75.0,
        math.sin(rad) if valid else 0.0,
        math.cos(rad) if valid else 1.0,
        1.0 if valid else 0.0,
    ]
    if speed_kmh is not None:
        spd = float(np.clip(speed_kmh, 0.0, 140.0)) if np.isfinite(speed_kmh) else 0.0
        vec.append(spd / SPEED_NORM_KMH)
    return np.array(vec, dtype=np.float32)


def mask_road_hud(road_rgb):
    """Zero out the tiny bottom-left minimap corner inside the 256x144 road frame (in-place copy)."""
    out = road_rgb.copy()
    out[ROAD_MM_MASK_Y:, :ROAD_MM_MASK_X] = 0
    return out


def strip_cyan_route_gpu(mm_f):
    """Erase cyan GTA GPS route lines from a float32 `(B, 3, H, W)` RGB minimap batch on GPU.

    Uses masked 11x11 neighborhood averaging so erased cyan lines blend seamlessly into the
    surrounding bright or dark minimap asphalt without leaving black holes or edge artifacts.
    """
    r, g, b = mm_f[:, 0:1], mm_f[:, 1:2], mm_f[:, 2:3]
    cyan = ((g - r > 0.14) & (b - r > 0.10) & (g > 0.36)).float()
    if cyan.max().item() < 0.5:
        return mm_f
    cyan_d = F.max_pool2d(cyan, kernel_size=5, stride=1, padding=2)
    keep = 1.0 - cyan_d
    num = F.avg_pool2d(mm_f * keep, kernel_size=11, stride=1, padding=5)
    den = F.avg_pool2d(keep, kernel_size=11, stride=1, padding=5).clamp_min(1e-3)
    fill = num / den
    return mm_f * keep + fill * cyan_d


class NavDrivingPolicy(nn.Module):
    """Multi-modal PyTorch driving policy: stacked road frames + minimap + GPS -> action chunk.

    Supports four backward-compatible architectures:
      - `arch="v1"`: plain concat, 6-D GPS -> `[steer, throttle, brake]`
      - `arch="v2"`: GPS+minimap FiLM gating on road features + 6-D GPS skip -> `[steer, throttle, brake]`
      - `arch="v3"`: FiLM gating + 7-D nav/ego-speed input (`cur_speed`) + dedicated speed-blind
                     `speed_head` predicting future `target_speed` (km/h) so the policy never
                     confuses coasting at 40 km/h with being stalled at 0 km/h.
      - `arch="v4"`: V3 speed-aware architecture trained with cyan-route erasure, Hindsight Turn
                     Intent, and No-Waypoint Free-Roam dropout so it drives cleanly BOTH with a
                     GPS waypoint (`gps_valid=1`) AND without any waypoint (`gps_valid=0`).
    """

    def __init__(self, pretrained_road=True, dropout=0.20, arch="v1"):
        """Build the 3-branch encoder (MobileNetV3-Small road + spatial minimap CNN + GPS MLP)."""
        super().__init__()
        self.arch = arch
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained_road else None
        backbone = mobilenet_v3_small(weights=weights)

        # Adapt the first 3-channel conv to accept NUM_HISTORY stacked RGB frames (9 channels)
        # while preserving pretrained ImageNet edge/color filters by dividing weights by NUM_HISTORY.
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            3 * NUM_HISTORY,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.repeat(1, NUM_HISTORY, 1, 1) / float(NUM_HISTORY))
        backbone.features[0][0] = new_conv

        self.road_features = backbone.features
        # Keep a (2x3) spatial summary of the road too so left/right lane/obstacle position is sharp!
        self.road_pool = nn.AdaptiveAvgPool2d((2, 3))
        self.road_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576 * 6, 224),
            nn.LayerNorm(224),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Branch B: compact minimap encoder preserving (2x3) spatial layout (left/center/right route).
        self.mm_encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Linear(96 * 6, 96),
            nn.LayerNorm(96),
            nn.SiLU(inplace=True),
        )

        # Branch C: numerical GPS vector encoder (6-D route cues; speed is injected separately in v3/v4
        # so the target-speed head stays strictly speed-blind and cannot copy 0 km/h -> 0 km/h!).
        gps_dim = 64 if arch in ("v2", "v3", "v4") else 32
        self.gps_encoder = nn.Sequential(
            nn.Linear(6, gps_dim),
            nn.SiLU(inplace=True),
            nn.Linear(gps_dim, gps_dim),
            nn.SiLU(inplace=True),
        )

        if arch in ("v2", "v3", "v4"):
            # FiLM conditioning: minimap + GPS actively modulate road features so a sharp turn
            # command focuses the road encoder on the turn exit instead of straight-ahead clutter.
            self.nav_film = nn.Sequential(
                nn.Linear(96 + gps_dim, 160),
                nn.SiLU(inplace=True),
                nn.Linear(160, 224 * 2),
            )
            nav_dim = 224 + 96 + gps_dim + 6
            # V3/V4 adds live ego speed (`cur_speed / 80`) into the control head ONLY, while keeping
            # `speed_head` blind to `cur_speed` so it always asks "how fast SHOULD I go here?".
            head_in = nav_dim + (1 if arch in ("v3", "v4") else 0)
        else:
            self.nav_film = None
            head_in = 224 + 96 + gps_dim

        # Fusion head predicting NUM_HORIZON future [steer, throttle, brake] triplets.
        self.head = nn.Sequential(
            nn.Linear(head_in, 160),
            nn.LayerNorm(160),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(160, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, NUM_HORIZON * 3),
        )

        if arch in ("v3", "v4"):
            # Dedicated desired-speed head (speed-blind): predicts future target speed (norm / 80 km/h)
            # across NUM_HORIZON steps from road + minimap + 6-D GPS alone.
            self.speed_head = nn.Sequential(
                nn.Linear(nav_dim, 96),
                nn.LayerNorm(96),
                nn.SiLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(96, NUM_HORIZON),
            )
        else:
            self.speed_head = None

    def forward(self, road_stack, minimap, gps_vec):
        """Run forward pass and return bounded tensor (B, H, 3) for v1/v2 or (B, H, 4) for v3."""
        r_feat = self.road_proj(self.road_pool(self.road_features(road_stack)))
        m_feat = self.mm_encoder(minimap)
        gps6 = gps_vec[:, :6]
        g_feat = self.gps_encoder(gps6)
        if self.nav_film is not None:
            film = self.nav_film(torch.cat([m_feat, g_feat], dim=1))
            gamma, beta = film.chunk(2, dim=1)
            r_feat = r_feat * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
            nav_fused = torch.cat([r_feat, m_feat, g_feat, gps6], dim=1)
            if self.arch in ("v3", "v4"):
                spd_in = gps_vec[:, 6:7] if gps_vec.shape[1] >= 7 else torch.zeros_like(gps6[:, :1])
                fused = torch.cat([nav_fused, spd_in], dim=1)
            else:
                fused = nav_fused
        else:
            nav_fused = None
            fused = torch.cat([r_feat, m_feat, g_feat], dim=1)

        raw = self.head(fused).view(-1, NUM_HORIZON, 3)
        steer = torch.tanh(raw[:, :, 0:1])        # [-1, +1]
        throttle = torch.sigmoid(raw[:, :, 1:2])  # [0, 1]
        brake = torch.sigmoid(raw[:, :, 2:3])     # [0, 1]
        if self.speed_head is not None:
            spd_scale = MAX_TARGET_SPEED_KMH / SPEED_NORM_KMH
            tgt_spd = torch.sigmoid(self.speed_head(nav_fused)).unsqueeze(2) * spd_scale
            return torch.cat([steer, throttle, brake, tgt_spd], dim=2)
        return torch.cat([steer, throttle, brake], dim=2)


class NeuralPolicyRunner:
    """Stateful 20 Hz live inference wrapper for `NavDrivingPolicy` inside `drive_test.py`."""

    def __init__(self, checkpoint_path, steer_slew=0.18, horizon_blend=0.25):
        """Load trained weights onto CUDA (FP16) and warm up one dummy pass."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"
        self.steer_slew = steer_slew
        self.horizon_blend = horizon_blend

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.crop = tuple(ckpt.get("crop", (0.10, 0.96, 0.00, 1.00)))
        self.frame_size = tuple(ckpt.get("frame_size", (256, 144)))   # (W, H)
        self.mm_size = tuple(ckpt.get("minimap_size", (160, 96)))     # (W, H)

        self.arch = str(ckpt.get("arch", "v1"))
        self.model = NavDrivingPolicy(pretrained_road=False, dropout=0.0, arch=self.arch).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        # Precompute GPU normalization tensors so live preprocessing stays under ~0.5 ms.
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self._road_mean = mean.repeat(1, NUM_HISTORY, 1, 1)
        self._road_std = std.repeat(1, NUM_HISTORY, 1, 1)

        self._hist = deque(maxlen=abs(min(HISTORY_OFFSETS)) + 1)
        self._last_steer = 0.0

        # Warm up CUDA kernels so tick #1 hits full speed immediately.
        gps_in_dim = 7 if self.arch in ("v3", "v4") else 6
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=self.use_fp16):
            w, h = self.frame_size
            mw, mh = self.mm_size
            self.model(
                torch.zeros((1, 3 * NUM_HISTORY, h, w), device=self.device),
                torch.zeros((1, 3, mh, mw), device=self.device),
                torch.zeros((1, gps_in_dim), device=self.device),
            )
        val_mae = ckpt.get("val_steer_mae", float("nan"))
        print(f"NeuralPolicy ready ({self.arch}): {checkpoint_path} on {self.device} "
              f"({'FP16' if self.use_fp16 else 'FP32'}, val_steer_mae={val_mae:.3f})")

    def reset(self):
        """Clear frame history and steering smoothing (call on engage / pause / reset)."""
        self._hist.clear()
        self._last_steer = 0.0

    def _prep_road(self, frame_rgb):
        """Crop & resize full game frame to match `record.py` v2 road input exactly."""
        fh, fw = frame_rgb.shape[:2]
        t, b, l, r = self.crop
        crop = frame_rgb[int(t * fh):int(b * fh), int(l * fw):int(r * fw)]
        resized = cv2.resize(crop, self.frame_size, interpolation=cv2.INTER_AREA)
        return mask_road_hud(resized)

    def _prep_minimap(self, mm_rgb):
        """Resize unobstructed minimap crop to match `record.py` v2 minimap input exactly."""
        return cv2.resize(mm_rgb, self.mm_size, interpolation=cv2.INTER_AREA)

    def step(self, frame_rgb, mm_rgb, heading_deg=None, bend_deg=0.0, car_yaw_deg=0.0, speed_kmh=0.0):
        """Run one 20 Hz forward pass and return smoothed `PolicyResult`."""
        t0 = time.perf_counter()
        road_u8 = self._prep_road(frame_rgb)
        mm_u8 = self._prep_minimap(mm_rgb)

        # Fill history buffer cleanly on the first frame so early ticks never crash or read zeros.
        if not self._hist:
            for _ in range(self._hist.maxlen):
                self._hist.append(road_u8)
        else:
            self._hist.append(road_u8)

        # Pick stacked frames at exact offsets (-6, -3, 0) from the rolling deque.
        n_buf = len(self._hist)
        stacked = np.concatenate(
            [self._hist[max(0, n_buf - 1 + off)] for off in HISTORY_OFFSETS],
            axis=2,
        )  # (H, W, 9) uint8

        road_t = torch.from_numpy(stacked).to(self.device, non_blocking=True)
        road_t = road_t.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        road_t = (road_t - self._road_mean) / self._road_std

        mm_t = torch.from_numpy(mm_u8).to(self.device, non_blocking=True)
        mm_t = mm_t.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

        spd_arg = speed_kmh if self.arch in ("v3", "v4") else None
        gps_t = torch.from_numpy(encode_gps_vector(heading_deg, bend_deg, car_yaw_deg, speed_kmh=spd_arg))
        gps_t = gps_t.unsqueeze(0).to(self.device, non_blocking=True)

        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=self.use_fp16):
            pred = self.model(road_t, mm_t, gps_t)[0].float().cpu().numpy()  # (3, 3) or (3, 4)

        infer_ms = (time.perf_counter() - t0) * 1000.0

        # Blend current step (t+0.0s) with slight anticipation from t+0.2s for smoother lines.
        raw_steer = float((1.0 - self.horizon_blend) * pred[0, 0] + self.horizon_blend * pred[1, 0])
        throttle = float(np.clip(pred[0, 1], 0.0, 1.0))
        brake = float(np.clip(pred[0, 2], 0.0, 1.0))
        target_speed = None
        if pred.shape[1] >= 4:
            # Blend t+0.25s and t+0.50s predicted target speed for smooth anticipation into bends/stops.
            target_speed = float(np.clip((0.6 * pred[0, 3] + 0.4 * pred[1, 3]) * SPEED_NORM_KMH, 0.0, MAX_TARGET_SPEED_KMH))

        # Suppress tiny deadzone noise on triggers so gas & brake never fight each other.
        if brake < 0.08:
            brake = 0.0
        if throttle < 0.06 or brake >= 0.25:
            throttle = 0.0

        # Light slew-rate limit prevents single-frame twitchiness under ~300 ms lag.
        delta = float(np.clip(raw_steer - self._last_steer, -self.steer_slew, self.steer_slew))
        steer = float(np.clip(self._last_steer + delta, -1.0, 1.0))
        self._last_steer = steer

        return PolicyResult(
            steer=steer,
            throttle=throttle,
            brake=brake,
            future_steers=tuple(float(pred[k, 0]) for k in range(NUM_HORIZON)),
            infer_ms=infer_ms,
            target_speed=target_speed,
        )
