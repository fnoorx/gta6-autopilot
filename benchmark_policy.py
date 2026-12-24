"""
benchmark_policy.py - Standardized offline + live benchmark suite for Milestone 6 neural policies.

Evaluates every `data/models/policy_v*.pt` checkpoint on the exact same pinned held-out validation
episodes (`ep_20261214_194419.h5`, `ep_20261214_194714.h5`), aggregates live closed-loop session
traces from `data/recordings/sessions/`, writes a version-by-version Markdown table to
`data/progress/BENCHMARKS.md`, and saves a side-by-side comparison chart in
`data/progress/m6_neural_policy/policy_versions_compare.png`.

Usage:
    python benchmark_policy.py
"""
import argparse
import csv
import glob
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from policy import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_HISTORY,
    NavDrivingPolicy,
    SPEED_NORM_KMH,
    strip_cyan_route_gpu,
)
from train_policy import (
    CTRL_WEIGHTS,
    HORIZON_WEIGHTS,
    DrivingDataset,
    compute_loss,
    load_episodes,
)

# Fixed held-out validation benchmark episodes (never moved, so V1/V2/V3+ stay apples-to-apples).
DEFAULT_VAL_NAMES = ("ep_20261214_194419.h5", "ep_20261214_194714.h5")
OUT_MD = os.path.join("data", "progress", "BENCHMARKS.md")
OUT_PNG = os.path.join("data", "progress", "m6_neural_policy", "policy_versions_compare.png")


def _pearson(a, b):
    """Compute Pearson correlation coefficient safely (returns 0.0 on constant arrays)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa, sb = a.std(), b.std()
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def benchmark_checkpoint(ckpt_path, val_loader, device, road_mean, road_std, h_w, c_w):
    """Evaluate one saved policy checkpoint on the fixed held-out loader + measure FP16 latency."""
    use_fp16 = device.type == "cuda"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = str(ckpt.get("arch", "v1"))
    model = NavDrivingPolicy(pretrained_road=False, dropout=0.0, arch=arch).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    # Measure single-frame live FP16 GPU latency (batch=1, matching 20 Hz closed-loop inference).
    fw, fh = tuple(ckpt.get("frame_size", (256, 144)))
    mw, mh = tuple(ckpt.get("minimap_size", (160, 96)))
    gps_in_dim = 7 if arch in ("v3", "v4") else 6
    x_d = torch.zeros((1, 3 * NUM_HISTORY, fh, fw), device=device)
    m_d = torch.zeros((1, 3, mh, mw), device=device)
    g_d = torch.zeros((1, gps_in_dim), device=device)
    with torch.amp.autocast("cuda", enabled=use_fp16):
        for _ in range(5):
            model(x_d, m_d, g_d)
        if use_fp16:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            model(x_d, m_d, g_d)
        if use_fp16:
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0 / 40.0

    # Full held-out pass over all unseen validation frames (compute 3-ch control loss apples-to-apples).
    # Also evaluate No-Waypoint Free-Roam accuracy on gentle/straight roads (|h|<22d, |b|<25d) with
    # cyan GPS erased from the minimap and gps_valid=0!
    tot_loss, n_batches = 0.0, 0
    preds_all, tgts_all, gps_all = [], [], []
    spd_errs = []
    nowp_errs = []
    for road_u8, mm_u8, gps_t, tgt_t in val_loader:
        road_t = (road_u8.to(device, non_blocking=True).float().div_(255.0) - road_mean) / road_std
        mm_t = mm_u8.to(device, non_blocking=True).float().div_(255.0)
        gps_d = gps_t[:, :gps_in_dim].to(device, non_blocking=True)
        tgt_d = tgt_t.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            pred = model(road_t, mm_t, gps_d)
            loss = compute_loss(pred[:, :, :3], tgt_d[:, :, :3], h_w, c_w)
        # Counterfactual No-Waypoint check on non-ambiguous road/curve frames (FP32 avoids Turing FP16
        # cuDNN NaN on irregular boolean-indexed batch sizes).
        gentle = (gps_d[:, 0].abs() < (22.0 / 90.0)) & (gps_d[:, 1].abs() < (25.0 / 90.0))
        if gentle.any():
            mm_clean = strip_cyan_route_gpu(mm_t[gentle].contiguous())
            gps_nowp = gps_d[gentle].clone()
            gps_nowp[:, 0] = 0.0
            gps_nowp[:, 1] = 0.0
            gps_nowp[:, 3] = 0.0
            gps_nowp[:, 4] = 1.0
            gps_nowp[:, 5] = 0.0
            p_nowp = model(road_t[gentle].contiguous(), mm_clean, gps_nowp)[:, 0, 0]
            nowp_errs.append((p_nowp - tgt_d[gentle, 0, 0]).abs().float().cpu().numpy())
        tot_loss += float(loss.item())
        n_batches += 1
        p0 = pred[:, 0, :].float().cpu().numpy()
        t0_np = tgt_d[:, 0, :].float().cpu().numpy()
        preds_all.append(p0[:, :3])
        tgts_all.append(t0_np[:, :3])
        gps_all.append(gps_t[:, 0].numpy() * 90.0)
        if p0.shape[1] >= 4 and t0_np.shape[1] >= 4:
            spd_errs.append(np.abs(p0[:, 3] - t0_np[:, 3]) * SPEED_NORM_KMH)

    P = np.concatenate(preds_all, axis=0)
    T = np.concatenate(tgts_all, axis=0)
    H = np.concatenate(gps_all, axis=0)
    spd_mae = float(np.mean(np.concatenate(spd_errs))) if spd_errs else float("nan")
    nowp_steer_mae = float(np.mean(np.concatenate(nowp_errs))) if nowp_errs else float("nan")

    # Human-turn subset (|S| >= 0.30) and sharp-GPS subset (|heading| >= 35 deg).
    turn_m = np.abs(T[:, 0]) >= 0.30
    gps_m = np.abs(H) >= 35.0
    gps_sign = np.sign(H[gps_m])
    gps_aligned = P[gps_m, 0] * gps_sign  # positive = steering into the turn, negative = wrong way!

    return {
        "name": os.path.splitext(os.path.basename(ckpt_path))[0],
        "arch": arch,
        "params_m": n_params / 1e6,
        "best_epoch": int(ckpt.get("epoch", 0)),
        "train_eps": len(ckpt.get("train_episodes", [])),
        "infer_ms": infer_ms,
        "val_loss": tot_loss / max(1, n_batches),
        "steer_mae": float(np.mean(np.abs(P[:, 0] - T[:, 0]))),
        "steer_r": _pearson(P[:, 0], T[:, 0]),
        "turn_mae": float(np.mean(np.abs(P[turn_m, 0] - T[turn_m, 0]))) if np.any(turn_m) else float("nan"),
        "turn_dir": float(np.mean(np.sign(P[turn_m, 0]) == np.sign(T[turn_m, 0])) * 100.0) if np.any(turn_m) else 0.0,
        "gps_wrong_way": float(np.mean(gps_aligned < -0.05) * 100.0) if np.any(gps_m) else 0.0,
        "gps_commit": float(np.mean(gps_aligned)) if np.any(gps_m) else 0.0,
        "thr_mae": float(np.mean(np.abs(P[:, 1] - T[:, 1]))),
        "thr_r": _pearson(P[:, 1], T[:, 1]),
        "brk_mae": float(np.mean(np.abs(P[:, 2] - T[:, 2]))),
        "spd_mae": spd_mae,
        "nowp_steer_mae": nowp_steer_mae,
        "steer_min": float(P[:, 0].min()),
        "steer_max": float(P[:, 0].max()),
        "preds": P,
        "tgts": T,
    }


def summarize_live_sessions(sessions_root=os.path.join("data", "recordings", "sessions")):
    """Aggregate closed-loop session trace metrics grouped by controller/policy tag."""
    groups = {}
    for tr in sorted(glob.glob(os.path.join(sessions_root, "*", "*", "trace.csv"))):
        folder = os.path.basename(os.path.dirname(tr))
        # Tag examples: 211501_fsd_neural_policy_v1 -> policy_v1, 175525_fsd_standard -> m4_standard
        if "neural_" in folder:
            tag = folder.split("neural_", 1)[1]
        elif folder.startswith("175525_"):
            tag = "m4_modular_ref"
        else:
            continue
        with open(tr, "r", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) < 20:
            continue
        eng = [r for r in rows if r.get("engaged") == "1"]
        if not eng:
            continue
        dur_s = float(eng[-1]["t_rel"]) - float(eng[0]["t_rel"])
        spds = np.array([float(r["speed"]) for r in eng if r.get("speed")], dtype=np.float32)
        end_reason = rows[-1].get("reason", "") or rows[-1].get("fsd_state", "")
        arrived = any(r.get("fsd_state") == "ARRIVED" for r in rows)
        groups.setdefault(tag, []).append({
            "folder": folder,
            "dur_s": dur_s,
            "med_spd": float(np.median(spds)) if spds.size else 0.0,
            "max_spd": float(np.max(spds)) if spds.size else 0.0,
            "arrived": arrived,
            "end_reason": end_reason,
        })
    return groups


def save_comparison_chart(results, out_png, val_label):
    """Render a clean side-by-side visual comparing Human vs every policy version on held-out driving."""
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    n = min(1000, len(results[0]["tgts"]))  # first 50 seconds of held-out episode #1
    W, H = 1360, 620
    canvas = np.full((H, W, 3), 22, dtype=np.uint8)
    palette = [
        (255, 200, 60),   # v1: cyan-gold
        (90, 255, 130),   # v2: bright green
        (255, 120, 220),  # v3: magenta
        (100, 190, 255),  # v4: orange-sky
    ]

    cv2.putText(canvas, f"Held-Out Benchmark ({val_label}) — Human (White) vs Policy Versions",
                (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 1, cv2.LINE_AA)

    # Dynamic non-overlapping legend bar using actual rendered text width.
    lx = 16
    cv2.putText(canvas, "Human", (lx, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 2, cv2.LINE_AA)
    lx += 78
    for i, r in enumerate(results):
        col = palette[i % len(palette)]
        spd_part = f" Spd={r['spd_mae']:.1f}" if np.isfinite(r["spd_mae"]) else ""
        txt = f"{r['name']} (MAE={r['steer_mae']:.3f} Dir={r['turn_dir']:.0f}% WW={r['gps_wrong_way']:.1f}%{spd_part})"
        cv2.putText(canvas, txt, (lx, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx += tw + 24

    panels = [
        ("STEER (-1..+1)", 0, -1.0, 1.0, 70, 270),
        ("THROTTLE (0..1)", 1, 0.0, 1.0, 290, 445),
        ("BRAKE (0..1)", 2, 0.0, 1.0, 465, 600),
    ]
    x0, x1 = 76, W - 20
    xs = np.linspace(x0, x1, n)
    tgts = results[0]["tgts"]

    for label, col_idx, vmin, vmax, y0, y1 in panels:
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (55, 55, 55), 1)
        if vmin < 0.0:
            ym = (y0 + y1) // 2
            cv2.line(canvas, (x0, ym), (x1, ym), (65, 65, 65), 1)
        cv2.putText(canvas, label, (8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA)

        def _pts(arr):
            yn = np.clip((arr[:n, col_idx] - vmin) / (vmax - vmin), 0.0, 1.0)
            ys = y1 - yn * (y1 - y0)
            return np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32).reshape(-1, 1, 2)

        cv2.polylines(canvas, [_pts(tgts)], False, (220, 220, 220), 2, cv2.LINE_AA)
        for i, r in enumerate(results):
            cv2.polylines(canvas, [_pts(r["preds"])], False, palette[i % len(palette)], 2, cv2.LINE_AA)

    cv2.imwrite(out_png, canvas)


def write_markdown_report(results, live_groups, val_names, n_val_samples, out_md):
    """Write a clean, git-friendly Markdown benchmark ledger under `data/progress/BENCHMARKS.md`."""
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    lines = [
        "# Neural Policy Version Benchmarks (Milestone 6)",
        "",
        f"Fixed unseen held-out benchmark: **{n_val_samples:,} frames** (`{', '.join(val_names)}`).",
        "Lower is better for MAE/Loss/Wrong-Way; higher is better for `Steer r`, `TurnDir`, and `GPS Commit`.",
        "",
        "## 1. Offline Held-Out Comparison (Apples-to-Apples)",
        "",
        "| Version | Arch | Params | Train Eps | Best Ep | FP16 ms | VaLoss | Steer MAE | Steer r | NoWP MAE | Turn MAE | TurnDir | GPS>=35° Wrong-Way | GPS>=35° Commit | Thr MAE | Brk MAE | Spd MAE | Steer Range |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        spd_cell = f"{r['spd_mae']:.1f} km/h" if np.isfinite(r["spd_mae"]) else "--"
        lines.append(
            f"| `{r['name']}` | `{r['arch']}` | {r['params_m']:.2f}M | {r['train_eps']} | {r['best_epoch']} | "
            f"{r['infer_ms']:.2f} | **{r['val_loss']:.4f}** | **{r['steer_mae']:.4f}** | {r['steer_r']:.2f} | "
            f"**{r['nowp_steer_mae']:.4f}** | {r['turn_mae']:.4f} | **{r['turn_dir']:.1f}%** | **{r['gps_wrong_way']:.1f}%** | "
            f"{r['gps_commit']:+.3f} | {r['thr_mae']:.4f} | {r['brk_mae']:.4f} | {spd_cell} | "
            f"`[{r['steer_min']:+.2f}..{r['steer_max']:+.2f}]` |"
        )

    lines += [
        "",
        "![Policy versions held-out comparison](m6_neural_policy/policy_versions_compare.png)",
        "",
        "## 2. Live Closed-Loop Sessions Summary",
        "",
        "| Model / Controller | Runs | Total Engaged | Longest Run | Med / Max Speed | Arrivals | Latest Session |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for tag, runs in sorted(live_groups.items()):
        tot_s = sum(x["dur_s"] for x in runs)
        longest = max(x["dur_s"] for x in runs)
        med_spd = float(np.median([x["med_spd"] for x in runs]))
        max_spd = max(x["max_spd"] for x in runs)
        arr = sum(1 for x in runs if x["arrived"])
        latest = runs[-1]["folder"]
        lines.append(
            f"| `{tag}` | {len(runs)} | {tot_s:.1f}s | {longest:.1f}s | "
            f"{med_spd:.0f} / {max_spd:.0f} km/h | {arr} | `{latest}` |"
        )
    lines.append("")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Benchmark all saved neural driving policy versions")
    ap.add_argument("--models-glob", default=os.path.join("data", "models", "policy_v*.pt"))
    ap.add_argument("--data-dir", default=os.path.join("data", "episodes"))
    ap.add_argument("--val-names", default=",".join(DEFAULT_VAL_NAMES))
    ap.add_argument("--out-md", default=OUT_MD)
    ap.add_argument("--out-png", default=OUT_PNG)
    a = ap.parse_args()

    ckpts = sorted(glob.glob(a.models_glob))
    if not ckpts:
        raise SystemExit(f"No checkpoints found matching {a.models_glob}")

    val_names = [s.strip() for s in a.val_names.split(",") if s.strip()]
    val_paths = [os.path.join(a.data_dir, n) for n in val_names]
    missing = [p for p in val_paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"Missing pinned validation episodes: {missing}")

    print(f"Loading pinned held-out benchmark ({len(val_paths)} episodes + Radial VO speed)...")
    val_eps = load_episodes(val_paths, need_speed=True)
    val_ds = DrivingDataset(val_eps, augment=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    road_mean = mean.repeat(1, NUM_HISTORY, 1, 1)
    road_std = std.repeat(1, NUM_HISTORY, 1, 1)
    h_w = torch.tensor(HORIZON_WEIGHTS, device=device).view(1, len(HORIZON_WEIGHTS), 1)
    c_w = torch.tensor(CTRL_WEIGHTS, device=device).view(1, 1, 3)

    results = []
    print(f"\nEvaluating {len(ckpts)} checkpoint(s) on {len(val_ds):,} unseen frames ({device})...\n")
    print(f"{'Version':12s} | {'Arch':4s} | {'ms':>5s} | {'VaLoss':>7s} | {'SteerMAE':>8s} | {'r':>4s} | "
          f"{'NoWPMAE':>7s} | {'TurnMAE':>7s} | {'TurnDir':>7s} | {'WrongWay':>8s} | {'Commit':>7s} | {'ThrMAE':>6s} | {'BrkMAE':>6s} | {'SpdMAE':>6s}")
    print("-" * 131)
    for p in ckpts:
        r = benchmark_checkpoint(p, val_loader, device, road_mean, road_std, h_w, c_w)
        results.append(r)
        spd_s = f"{r['spd_mae']:5.1f}" if np.isfinite(r["spd_mae"]) else "   --"
        print(f"{r['name']:12s} | {r['arch']:4s} | {r['infer_ms']:5.2f} | {r['val_loss']:7.4f} | "
              f"{r['steer_mae']:8.4f} | {r['steer_r']:4.2f} | {r['nowp_steer_mae']:7.4f} | {r['turn_mae']:7.4f} | {r['turn_dir']:6.1f}% | "
              f"{r['gps_wrong_way']:7.1f}% | {r['gps_commit']:+7.3f} | {r['thr_mae']:6.4f} | {r['brk_mae']:6.4f} | {spd_s:>6s}")

    live_groups = summarize_live_sessions()
    save_comparison_chart(results, a.out_png, val_names[0])
    write_markdown_report(results, live_groups, val_names, len(val_ds), a.out_md)
    print(f"\nSaved benchmark ledger -> {a.out_md}")
    print(f"Saved comparison chart -> {a.out_png}")


if __name__ == "__main__":
    main()
