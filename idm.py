"""
idm.py - Milestone 7 (Step 1): Waypoint-Free Bi-Directional Inverse Dynamics Model (PyTorch FP16).

Recovers human controller inputs `[steer, throttle, brake]` purely from raw driving video by
peeking into the near future (`t-0.15s .. t+0.60s`), matching the empirically measured ~550 ms
peak delay between DualSense action and GTA 6 car/chase-camera visual response (`r = +0.66`).

Key design guarantees:
  - 100% Waypoint-Free: cyan GPS route lines are actively erased from the minimap inputs via
    masked neighbor inpainting, so the IDM works identically on unrouted YouTube gameplay and
    free-roam driving without ever needing a waypoint.
  - Car-Agnostic Kinematics: fuses 6-frame bi-directional road stack (MobileNetV3-Small),
    2-frame cyan-stripped minimap motion (`t` and `t+10`), and a 13-D pure-pixel kinematic
    vector (Radial VO speeds, forward/backward accelerations, and horizon optical-flow pan).
  - Self-Verified: evaluated on the pinned unseen human episodes (`ep_20261214_194419.h5`,
    `ep_20261214_194714.h5`) to prove auto-labeling fidelity before ingesting external video.

Usage:
    python idm.py --epochs 16 --out data/models/idm_v1.pt
"""
import argparse
import glob
import os
import time

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from policy import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ROAD_MM_MASK_X,
    ROAD_MM_MASK_Y,
    SPEED_NORM_KMH,
    strip_cyan_route_gpu,
)
from train_policy import (
    _load_or_compute_speed,
    save_eval_plot,
    smooth_steer_zero_phase,
)

# Bi-directional frame offsets (20 Hz ticks) spanning t-0.15s to t+0.60s (covers ~550 ms peak lag).
IDM_OFFSETS = (-3, 0, 3, 6, 9, 12)
IDM_NUM_FRAMES = len(IDM_OFFSETS)
IDM_MM_DELTA = 10            # compare cyan-stripped minimap at t and t+0.50s
IDM_KIN_DIM = 13             # 5 VO speeds + 4 VO accels + 4 horizon yaw-pan windows
IDM_CTRL_WEIGHTS = (2.8, 1.2, 1.8)
DEFAULT_VAL_NAMES = ("ep_20261214_194419.h5", "ep_20261214_194714.h5")


def strip_cyan_route_np(mm_rgb):
    """Erase cyan GPS route pixels from a single `(H, W, 3)` uint8 RGB minimap using Telea inpaint."""
    hsv = cv2.cvtColor(mm_rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 0] >= 75) & (hsv[:, :, 0] <= 112) &
            (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 85)).astype(np.uint8) * 255
    if int(mask.max()) == 0:
        return mm_rgb
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(mask, k)
    bgr = cv2.cvtColor(mm_rgb, cv2.COLOR_RGB2BGR)
    cleaned = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)


def compute_horizon_pan(frames_rgb, t_arr=None):
    """Estimate frame-to-frame horizontal camera yaw pan (px/tick) on the upper road horizon band.

    Positive pan means the camera turned right (horizon shifted left). Empirically correlates
    `r = +0.66` with DualSense steering at ~550 ms lag, completely independent of car model or GPS.
    """
    n, h, w, _ = frames_rgb.shape
    y0, y1 = int(h * 0.14), int(h * 0.58)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    pan = np.zeros(n, dtype=np.float32)
    prev = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)[y0:y1, x0:x1].astype(np.float32)
    # Apply a Hann window once to suppress border-wrap artifacts in FFT phase correlation.
    hann = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)

    for i in range(1, n):
        cur = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY)[y0:y1, x0:x1].astype(np.float32)
        if t_arr is not None and not (0.01 <= float(t_arr[i] - t_arr[i - 1]) <= 0.35):
            prev = cur
            continue
        (dx, _), resp = cv2.phaseCorrelate(prev, cur, hann)
        if resp >= 0.08 and abs(dx) <= 24.0:
            pan[i] = float(-dx)
        prev = cur
    return pan


def _load_or_compute_pan(ep_path, frames_rgb, t_arr):
    """Load cached horizon pan from `.pan_cache.npz` alongside `.speed_cache.npz`, or compute once."""
    cache_path = os.path.join(os.path.dirname(ep_path), ".pan_cache.npz")
    key = os.path.basename(ep_path)
    cache = {}
    if os.path.exists(cache_path):
        with np.load(cache_path) as z:
            for k in z.files:
                cache[k] = z[k]
    if key in cache and len(cache[key]) == len(t_arr):
        return cache[key].astype(np.float32)
    pan = compute_horizon_pan(frames_rgb, t_arr)
    cache[key] = pan
    np.savez_compressed(cache_path, **cache)
    return pan


def build_kinematic_vector(speeds, pan, idx):
    """Build the 13-D bi-directional kinematic feature vector at frame index `idx`."""
    n = len(speeds)

    def _s(k):
        return float(speeds[max(0, min(n - 1, k))])

    def _p_mean(a, b):
        lo = max(0, min(n - 1, a))
        hi = max(lo + 1, min(n, b))
        return float(np.mean(pan[lo:hi]))

    s_m4 = _s(idx - 4)
    s_0 = _s(idx)
    s_p4 = _s(idx + 4)
    s_p8 = _s(idx + 8)
    s_p12 = _s(idx + 12)

    return np.array([
        s_m4 / SPEED_NORM_KMH,
        s_0 / SPEED_NORM_KMH,
        s_p4 / SPEED_NORM_KMH,
        s_p8 / SPEED_NORM_KMH,
        s_p12 / SPEED_NORM_KMH,
        np.clip((s_p4 - s_0) / 30.0, -2.0, 2.0),
        np.clip((s_p8 - s_0) / 30.0, -2.0, 2.0),
        np.clip((s_p12 - s_0) / 30.0, -2.0, 2.0),
        np.clip((s_0 - s_m4) / 30.0, -2.0, 2.0),
        np.clip(_p_mean(idx - 3, idx + 1) / 8.0, -2.5, 2.5),
        np.clip(_p_mean(idx + 1, idx + 5) / 8.0, -2.5, 2.5),
        np.clip(_p_mean(idx + 5, idx + 10) / 8.0, -2.5, 2.5),
        np.clip(_p_mean(idx + 10, idx + 15) / 8.0, -2.5, 2.5),
    ], dtype=np.float32)


class InverseDynamicsModel(nn.Module):
    """Bi-directional pixel-to-control network (`frames[t-3..t+12]` + clean minimap + kinematics)."""

    def __init__(self, pretrained_road=True, dropout=0.25):
        """Construct the 3-branch bi-directional IDM (~2.0M params, ~6 ms FP16)."""
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained_road else None
        backbone = mobilenet_v3_small(weights=weights)

        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            3 * IDM_NUM_FRAMES,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.repeat(1, IDM_NUM_FRAMES, 1, 1) / float(IDM_NUM_FRAMES))
        backbone.features[0][0] = new_conv

        self.road_features = backbone.features
        self.road_pool = nn.AdaptiveAvgPool2d((2, 3))
        self.road_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576 * 6, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Branch B: 2 stacked cyan-stripped minimap frames (t and t+0.5s, 6 channels) to read
        # true world heading change of the road map independent of chase-cam follow lag.
        self.mm_encoder = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=5, stride=2, padding=2, bias=False),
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

        # Branch C: dense kinematic cues (Radial VO speeds, forward/back accels, horizon pan).
        self.kin_encoder = nn.Sequential(
            nn.Linear(IDM_KIN_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
        )

        # Predicts [steer, throttle, brake] at t with direct kinematic skip connection.
        self.head = nn.Sequential(
            nn.Linear(256 + 96 + 64 + IDM_KIN_DIM, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3),
        )

    def forward(self, road_stack, mm_pair, kin_vec):
        """Return bounded `[steer (-1..+1), throttle (0..1), brake (0..1)]` of shape `(B, 3)`."""
        r_feat = self.road_proj(self.road_pool(self.road_features(road_stack)))
        m_feat = self.mm_encoder(mm_pair)
        k_feat = self.kin_encoder(kin_vec)
        raw = self.head(torch.cat([r_feat, m_feat, k_feat, kin_vec], dim=1))
        steer = torch.tanh(raw[:, 0:1])
        thr = torch.sigmoid(raw[:, 1:2])
        brk = torch.sigmoid(raw[:, 2:3])
        return torch.cat([steer, thr, brk], dim=1)


def load_idm_episodes(ep_paths):
    """Load HDF5 v2 episodes (including no-GPS frames!) with VO speed + horizon pan caches."""
    episodes = []
    min_off = max(4, abs(min(IDM_OFFSETS)))
    max_off = max(14, max(IDM_OFFSETS), IDM_MM_DELTA)

    for path in ep_paths:
        ep_name = os.path.basename(path)
        with h5py.File(path, "r") as f:
            frames = f["frames"][:]
            minimap = f["minimap"][:]
            controls = f["controls"][:].astype(np.float32)
            valid = (f["valid"][:] > 0) if "valid" in f else np.ones(len(controls), dtype=bool)
            t = f["t"][:].astype(np.float64)
            crop = tuple(float(x) for x in f.attrs.get("crop", (0.10, 0.96, 0.00, 1.00)))
            frame_size = tuple(int(x) for x in f.attrs.get("frame_size", (256, 144)))
            mm_size = tuple(int(x) for x in f.attrs.get("minimap_size", (160, 96)))

        speeds = _load_or_compute_speed(path, frames, t, crop)
        pan = _load_or_compute_pan(path, frames, t)

        # Mask bottom-left HUD minimap inside road frames (same as policy training).
        frames[:, ROAD_MM_MASK_Y:, :ROAD_MM_MASK_X, :] = 0
        frames_chw = np.ascontiguousarray(frames.transpose(0, 3, 1, 2))
        mm_chw = np.ascontiguousarray(minimap.transpose(0, 3, 1, 2))

        controls_sm = controls.copy()
        controls_sm[:, 0] = smooth_steer_zero_phase(controls[:, 0])

        n = len(t)
        dt = np.diff(t, prepend=t[0])
        good_step = valid & (dt <= 0.35)
        kin_all = np.stack([build_kinematic_vector(speeds, pan, i) for i in range(n)], axis=0)

        indices, weights = [], []
        for i in range(min_off, n - max_off):
            if not np.all(good_step[i - min_off : i + max_off + 1]):
                continue
            abs_s = abs(float(controls_sm[i, 0]))
            brk = float(controls_sm[i, 2])
            thr = float(controls_sm[i, 1])
            w = 1.0
            if abs_s >= 0.45:
                w = 3.2
            elif abs_s >= 0.20:
                w = 2.0
            if brk >= 0.20:
                w = max(w, 3.0)
            elif abs_s < 0.05 and thr < 0.05 and brk < 0.05:
                w = 0.7
            indices.append(i)
            weights.append(w)

        episodes.append({
            "name": ep_name,
            "frames": frames_chw,
            "minimap": mm_chw,
            "controls": controls_sm,
            "kin": kin_all,
            "indices": np.asarray(indices, dtype=np.int32),
            "weights": np.asarray(weights, dtype=np.float32),
            "crop": crop,
            "frame_size": frame_size,
            "mm_size": mm_size,
        })
    return episodes


class IDMDataset(Dataset):
    """Dataset returning `(road_6fr_u8, mm_pair_u8, kin_13d, ctrl_3d)`."""

    def __init__(self, episodes):
        """Flatten valid continuous-window sample pointers across episodes."""
        self.episodes = episodes
        self.samples = []
        self.weights = []
        for ei, ep in enumerate(episodes):
            for fi, w in zip(ep["indices"], ep["weights"]):
                self.samples.append((ei, int(fi)))
                self.weights.append(float(w))
        self.weights = np.asarray(self.weights, dtype=np.float64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ei, fi = self.samples[idx]
        ep = self.episodes[ei]
        road = np.concatenate([ep["frames"][fi + off] for off in IDM_OFFSETS], axis=0)
        mm_pair = np.concatenate([ep["minimap"][fi], ep["minimap"][fi + IDM_MM_DELTA]], axis=0)
        return (
            torch.from_numpy(road),
            torch.from_numpy(mm_pair),
            torch.from_numpy(ep["kin"][fi]),
            torch.from_numpy(ep["controls"][fi]),
        )


def _prep_mm_pair_gpu(mm_u8, device, drop_mm_prob=0.0):
    """Normalize `(B, 6, H, W)` minimap pair on GPU and ALWAYS strip cyan GPS route lines."""
    mm_f = mm_u8.to(device, non_blocking=True).float().div_(255.0)
    m0 = strip_cyan_route_gpu(mm_f[:, 0:3])
    m1 = strip_cyan_route_gpu(mm_f[:, 3:6])
    out = torch.cat([m0, m1], dim=1)
    if drop_mm_prob > 0.0:
        # Randomly zero minimap 15% of the time so the IDM stays robust even if a YouTube HUD differs.
        keep = (torch.rand((out.shape[0], 1, 1, 1), device=device) >= drop_mm_prob).float()
        out = out * keep
    return out


def _augment_idm_gpu(road_f, mm_f, kin_t, tgt_t):
    """Photometric + horizontal-flip augmentation (exact symmetry for steer and pan!)."""
    b = road_f.shape[0]
    dev = road_f.device

    # 1. Horizontal mirror flip (50%): flip road + minimap horizontally, negate steer & pan!
    #    Valid for IDM because visual physics (car rotating left vs right) is 100% mirror-symmetric.
    flip = torch.rand(b, device=dev) < 0.50
    if flip.any():
        road_f = road_f.clone()
        mm_f = mm_f.clone()
        kin_t = kin_t.clone()
        tgt_t = tgt_t.clone()
        road_f[flip] = torch.flip(road_f[flip], dims=[3])
        mm_f[flip] = torch.flip(mm_f[flip], dims=[3])
        kin_t[flip, 9:13] = -kin_t[flip, 9:13]
        tgt_t[flip, 0] = -tgt_t[flip, 0]

    # 2. Brightness/contrast jitter (covers daytime, dusk, night, YouTube compression variance).
    do_col = (torch.rand((b, 1, 1, 1), device=dev) < 0.75).float()
    alpha = 1.0 + do_col * torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.28, 0.28)
    beta = do_col * torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.10, 0.10)
    road_f = (road_f * alpha + beta).clamp_(0.0, 1.0)
    return road_f, mm_f, kin_t, tgt_t


def _pearson(a, b):
    """Safe Pearson correlation coefficient."""
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def evaluate_idm(model, loader, device, road_mean, road_std, c_w, use_fp16=True):
    """Evaluate IDM accuracy on unseen human episodes (with cyan GPS lines stripped!)."""
    model.eval()
    tot_loss, n_batches = 0.0, 0
    preds_all, tgts_all = [], []
    for road_u8, mm_u8, kin_t, tgt_t in loader:
        road_t = (road_u8.to(device, non_blocking=True).float().div_(255.0) - road_mean) / road_std
        mm_t = _prep_mm_pair_gpu(mm_u8, device, drop_mm_prob=0.0)
        kin_t = kin_t.to(device, non_blocking=True)
        tgt_t = tgt_t.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            pred = model(road_t, mm_t, kin_t)
            loss = (F.smooth_l1_loss(pred, tgt_t, beta=0.06, reduction="none") * c_w).mean()
        tot_loss += float(loss.item())
        n_batches += 1
        preds_all.append(pred.float().cpu().numpy())
        tgts_all.append(tgt_t.float().cpu().numpy())

    P = np.concatenate(preds_all, axis=0)
    T = np.concatenate(tgts_all, axis=0)
    turn_m = np.abs(T[:, 0]) >= 0.30
    brk_pos = T[:, 2] >= 0.25
    brk_pred = P[:, 2] >= 0.25
    tp = int(np.sum(brk_pos & brk_pred))
    fp = int(np.sum((~brk_pos) & brk_pred))
    fn = int(np.sum(brk_pos & (~brk_pred)))
    brk_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

    return {
        "loss": tot_loss / max(1, n_batches),
        "steer_mae": float(np.mean(np.abs(P[:, 0] - T[:, 0]))),
        "steer_r": _pearson(P[:, 0], T[:, 0]),
        "turn_mae": float(np.mean(np.abs(P[turn_m, 0] - T[turn_m, 0]))) if np.any(turn_m) else float("nan"),
        "turn_dir": float(np.mean(np.sign(P[turn_m, 0]) == np.sign(T[turn_m, 0])) * 100.0) if np.any(turn_m) else 0.0,
        "thr_mae": float(np.mean(np.abs(P[:, 1] - T[:, 1]))),
        "thr_r": _pearson(P[:, 1], T[:, 1]),
        "brk_mae": float(np.mean(np.abs(P[:, 2] - T[:, 2]))),
        "brk_r": _pearson(P[:, 2], T[:, 2]),
        "brk_f1": brk_f1 * 100.0,
        "preds": P,
        "tgts": T,
    }


class IDMPredictor:
    """Fast batched FP16 inference wrapper used by `ingest_video.py` to auto-label raw videos."""

    def __init__(self, checkpoint_path=os.path.join("data", "models", "idm_v1.pt")):
        """Load trained IDM checkpoint onto CUDA (FP16) or CPU."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = InverseDynamicsModel(pretrained_road=False, dropout=0.0).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.val_steer_mae = float(ckpt.get("val_steer_mae", float("nan")))
        self.val_steer_r = float(ckpt.get("val_steer_r", float("nan")))

        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self._road_mean = mean.repeat(1, IDM_NUM_FRAMES, 1, 1)
        self._road_std = std.repeat(1, IDM_NUM_FRAMES, 1, 1)

    @torch.no_grad()
    def predict_episode(self, frames_rgb, minimap_rgb, speeds, pan, batch_size=64, lead_ticks=0):
        """Auto-label `[steer, throttle, brake]` for every frame in a 20 Hz video sequence.

        Args:
            frames_rgb: `(N, 144, 256, 3)` uint8 road frames.
            minimap_rgb: `(N, 96, 160, 3)` uint8 minimap frames (cyan routes auto-stripped on GPU).
            speeds: `(N,)` float32 Radial VO speeds (km/h).
            pan: `(N,)` float32 horizon horizontal pan (px/tick).
            lead_ticks: optional positive shift (e.g. `3` ticks / 150 ms) when aligning 0-lag
                        native PS5/YouTube captures to Chiaki-recorded timestamp semantics.

        Returns:
            controls `(N, 3)` float32 `[steer, throttle, brake]`, valid_mask `(N,)` bool.
        """
        n = len(frames_rgb)
        out = np.zeros((n, 3), dtype=np.float32)
        valid = np.zeros(n, dtype=bool)
        min_off = max(4, abs(min(IDM_OFFSETS)))
        max_off = max(14, max(IDM_OFFSETS), IDM_MM_DELTA)
        if n <= min_off + max_off + abs(lead_ticks) + 2:
            return out, valid

        fr = frames_rgb.copy()
        fr[:, ROAD_MM_MASK_Y:, :ROAD_MM_MASK_X, :] = 0
        fr_chw = np.ascontiguousarray(fr.transpose(0, 3, 1, 2))
        mm_chw = np.ascontiguousarray(minimap_rgb.transpose(0, 3, 1, 2))
        kin_all = np.stack([build_kinematic_vector(speeds, pan, i) for i in range(n)], axis=0)

        idxs = list(range(min_off, n - max_off))
        preds = np.zeros((len(idxs), 3), dtype=np.float32)
        for s in range(0, len(idxs), batch_size):
            batch_i = idxs[s : s + batch_size]
            road_b = np.stack(
                [np.concatenate([fr_chw[fi + off] for off in IDM_OFFSETS], axis=0) for fi in batch_i],
                axis=0,
            )
            mm_b = np.stack(
                [np.concatenate([mm_chw[fi], mm_chw[fi + IDM_MM_DELTA]], axis=0) for fi in batch_i],
                axis=0,
            )
            kin_b = kin_all[batch_i]

            road_t = (torch.from_numpy(road_b).to(self.device).float().div_(255.0) - self._road_mean) / self._road_std
            mm_t = _prep_mm_pair_gpu(torch.from_numpy(mm_b), self.device, drop_mm_prob=0.0)
            kin_t = torch.from_numpy(kin_b).to(self.device)
            with torch.amp.autocast("cuda", enabled=self.use_fp16):
                p = self.model(road_t, mm_t, kin_t).float().cpu().numpy()
            preds[s : s + len(batch_i)] = p

        # Apply optional lead alignment (native PS5 capture has ~150 ms less display lag than Chiaki).
        for k, fi in enumerate(idxs):
            dst = fi + int(lead_ticks)
            if 0 <= dst < n:
                out[dst] = preds[k]
                valid[dst] = True

        # Clean deadzone noise on predicted triggers & apply mild zero-phase steering polish.
        out[:, 0] = smooth_steer_zero_phase(out[:, 0])
        out[out[:, 2] < 0.08, 2] = 0.0
        out[out[:, 1] < 0.06, 1] = 0.0
        return out, valid


def main():
    ap = argparse.ArgumentParser(description="Train Waypoint-Free Bi-Directional IDM (Milestone 7)")
    ap.add_argument("--data-dir", default=os.path.join("data", "episodes"))
    ap.add_argument("--out", default=os.path.join("data", "models", "idm_v1.pt"))
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--val-names", default=",".join(DEFAULT_VAL_NAMES))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    ep_paths = sorted(glob.glob(os.path.join(a.data_dir, "*.h5")))
    pinned = {s.strip() for s in a.val_names.split(",") if s.strip()}
    val_paths = [p for p in ep_paths if os.path.basename(p) in pinned]
    train_paths = [p for p in ep_paths if os.path.basename(p) not in pinned]
    if not train_paths or not val_paths:
        raise SystemExit(f"Need train & val episodes in {a.data_dir} (found {len(train_paths)} / {len(val_paths)})")

    print(f"Loading {len(train_paths)} train + {len(val_paths)} held-out val episodes (+ VO speed & horizon pan)...")
    t_load = time.perf_counter()
    train_eps = load_idm_episodes(train_paths)
    val_eps = load_idm_episodes(val_paths)
    train_ds = IDMDataset(train_eps)
    val_ds = IDMDataset(val_eps)
    print(f"Loaded in {time.perf_counter() - t_load:.1f}s | train={len(train_ds):,} val={len(val_ds):,} samples")

    sampler = WeightedRandomSampler(torch.from_numpy(train_ds.weights), num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    model = InverseDynamicsModel(pretrained_road=True, dropout=a.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    road_mean = mean.repeat(1, IDM_NUM_FRAMES, 1, 1)
    road_std = std.repeat(1, IDM_NUM_FRAMES, 1, 1)
    c_w = torch.tensor(IDM_CTRL_WEIGHTS, device=device).view(1, 3)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\nTraining Waypoint-Free IDM ({n_params:.2f}M params) on {device} (FP16={use_fp16})...\n")
    print(f"{'Ep':>3s} | {'TrLoss':>7s} | {'VaLoss':>7s} | {'StrMAE':>6s} | {'Str_r':>5s} | "
          f"{'TrnMAE':>6s} | {'TrnDir':>6s} | {'ThrMAE':>6s} | {'Thr_r':>5s} | {'BrkMAE':>6s} | {'BrkF1':>5s} | {'Time':>5s}")
    print("-" * 102)

    best_loss = float("inf")
    best_ev = None
    no_improve = 0

    for epoch in range(1, a.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss, n_steps = 0.0, 0
        for road_u8, mm_u8, kin_t, tgt_t in train_loader:
            road_f = road_u8.to(device, non_blocking=True).float().div_(255.0)
            mm_f = _prep_mm_pair_gpu(mm_u8, device, drop_mm_prob=0.15)
            kin_t = kin_t.to(device, non_blocking=True)
            tgt_t = tgt_t.to(device, non_blocking=True)
            road_f, mm_f, kin_t, tgt_t = _augment_idm_gpu(road_f, mm_f, kin_t, tgt_t)
            road_t = (road_f - road_mean) / road_std

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                pred = model(road_t, mm_f, kin_t)
                loss = (F.smooth_l1_loss(pred, tgt_t, beta=0.06, reduction="none") * c_w).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        ev = evaluate_idm(model, val_loader, device, road_mean, road_std, c_w, use_fp16=use_fp16)
        dt_ep = time.perf_counter() - t0
        tr_avg = tr_loss / max(1, n_steps)

        star = ""
        if ev["loss"] < best_loss:
            best_loss = ev["loss"]
            best_ev = ev
            no_improve = 0
            star = " *"
            torch.save({
                "model_state": model.state_dict(),
                "offsets": IDM_OFFSETS,
                "mm_delta": IDM_MM_DELTA,
                "epoch": epoch,
                "val_loss": ev["loss"],
                "val_steer_mae": ev["steer_mae"],
                "val_steer_r": ev["steer_r"],
                "val_turn_mae": ev["turn_mae"],
                "val_turn_dir": ev["turn_dir"],
                "val_thr_mae": ev["thr_mae"],
                "val_thr_r": ev["thr_r"],
                "val_brk_mae": ev["brk_mae"],
                "val_brk_r": ev["brk_r"],
                "val_brk_f1": ev["brk_f1"],
                "val_episodes": [e["name"] for e in val_eps],
            }, a.out)
        else:
            no_improve += 1

        print(f"{epoch:3d} | {tr_avg:7.4f} | {ev['loss']:7.4f} | {ev['steer_mae']:6.4f} | {ev['steer_r']:5.2f} | "
              f"{ev['turn_mae']:6.4f} | {ev['turn_dir']:5.1f}% | {ev['thr_mae']:6.4f} | {ev['thr_r']:5.2f} | "
              f"{ev['brk_mae']:6.4f} | {ev['brk_f1']:4.1f}% | {dt_ep:4.1f}s{star}", flush=True)
        if no_improve >= a.patience:
            print(f"Early stopping after {a.patience} epochs without val improvement.", flush=True)
            break

    if best_ev is not None:
        plot_path = os.path.splitext(a.out)[0] + "_eval.png"
        save_eval_plot(
            best_ev["preds"], best_ev["tgts"], plot_path,
            title=f"Waypoint-Free IDM Held-Out | SteerMAE={best_ev['steer_mae']:.3f} r={best_ev['steer_r']:.2f} "
                  f"TurnDir={best_ev['turn_dir']:.1f}% Thr_r={best_ev['thr_r']:.2f} BrkF1={best_ev['brk_f1']:.1f}%",
        )
        print(f"\nSaved best IDM -> {a.out}")
        print(f"Saved visual eval -> {plot_path}")


if __name__ == "__main__":
    main()
