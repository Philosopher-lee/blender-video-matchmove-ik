#!/usr/bin/env python3
"""
Auto-calibrate per-shot camera focal length (lens_mm), pitch, and roll (gravity / ground plane orientation)
from any reference video using ETH Zurich GeoCalib (pinhole model), writing results into pose.json.

Usage:
  .venv/bin/python scripts/calibrate_camera_ground.py <video.mp4> <pose.json>
"""
import sys
import os
import json
import math
import cv2
import numpy as np
import torch
from geocalib import GeoCalib


def main():
    if len(sys.argv) < 3:
        print("Usage: calibrate_camera_ground.py <video.mp4> <pose.json>", file=sys.stderr)
        sys.exit(1)

    video_path = sys.argv[1]
    pose_json = sys.argv[2]

    with open(pose_json, "r", encoding="utf-8") as f:
        pdata = json.load(f)

    width = int(pdata["width"])
    height = int(pdata["height"])
    n_frames = int(pdata["frame_count"])
    shot_starts = pdata.get("shot_starts") or [1]

    # Store GeoCalib weights inside skill assets/torch_cache so offline runs work seamlessly
    skill_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = os.path.join(skill_dir, "assets", "torch_cache")
    os.makedirs(cache_dir, exist_ok=True)
    torch.hub.set_dir(cache_dir)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = GeoCalib(weights="pinhole").to(device)
    model.eval()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    seg_bounds = []
    for i, c in enumerate(shot_starts):
        s0 = c - 1
        s1 = (shot_starts[i + 1] - 1) if (i + 1 < len(shot_starts)) else n_frames
        seg_bounds.append((s0, s1))

    calibrations = []
    sensor_width_mm = 36.0

    for shot_i, (s0, s1) in enumerate(seg_bounds, start=1):
        seg_len = max(1, s1 - s0)
        sample_indices = sorted(set([
            s0 + min(2, seg_len - 1),
            s0 + seg_len // 2,
            s0 + (3 * seg_len) // 4,
        ]))

        f_mms, pitches, rolls, vfoves = [], [], [], []
        for fi in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
            with torch.no_grad():
                res = model.calibrate(img_t)
            cam = res["camera"]
            grav = res["gravity"]

            # Focal length in pixels (horizontal) -> 36mm full-frame equivalent lens_mm
            fx_px = float(cam.f[0, 0].detach().cpu().item())
            vfov_deg = math.degrees(float(cam.vfov[0].detach().cpu().item()))
            lens_mm = sensor_width_mm * (fx_px / float(width))

            # GeoCalib gravity rp: [roll_rad, pitch_rad]
            rp = grav.rp[0].detach().cpu().numpy()
            roll_deg = math.degrees(float(rp[0]))
            pitch_deg = math.degrees(float(rp[1]))

            f_mms.append(lens_mm)
            vfoves.append(vfov_deg)
            pitches.append(pitch_deg)
            rolls.append(roll_deg)

        if f_mms:
            lens_med = round(float(np.median(f_mms)), 2)
            vfov_med = round(float(np.median(vfoves)), 2)
            pitch_med = round(float(np.median(pitches)), 2)
            roll_med = round(float(np.median(rolls)), 2)
        else:
            lens_med, vfov_med, pitch_med, roll_med = 35.0, 38.0, 0.0, 0.0

        # Clamp extreme outliers to sane cinematography lens range
        lens_med = max(14.0, min(135.0, lens_med))
        entry = {
            "shot": shot_i,
            "start_frame": s0 + 1,
            "lens_mm": lens_med,
            "vfov_deg": vfov_med,
            "pitch_deg": pitch_med,
            "roll_deg": roll_med,
        }
        calibrations.append(entry)
        print(
            f"GeoCalib Shot {shot_i} (f{s0+1}-f{s1}): "
            f"lens={lens_med:.1f}mm (vfov={vfov_med:.1f}deg), pitch={pitch_med:+.2f}deg, roll={roll_med:+.2f}deg"
        )

    cap.release()
    pdata["camera_calibration"] = calibrations
    with open(pose_json, "w", encoding="utf-8") as f:
        json.dump(pdata, f)
    print(f"Saved GeoCalib camera/ground calibration -> {pose_json}")


if __name__ == "__main__":
    main()
