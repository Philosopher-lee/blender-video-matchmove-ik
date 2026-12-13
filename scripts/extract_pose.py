#!/usr/bin/env python3
"""
Extract per-frame 2D screen-space (u, v) and 3D world-space pose landmarks + shot cuts
from a reference video using OpenCV + MediaPipe Pose, with per-shot Savitzky-Golay smoothing.

Usage:
  .venv/bin/python scripts/extract_pose.py <input_video.mp4> <output_pose.json>
"""
import sys
import os
import json
import math
import cv2
import numpy as np
from scipy.signal import savgol_filter
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

JOINT_MAP = {
    "nose": 0,
    "l_eye": 2,
    "r_eye": 5,
    "l_ear": 7,
    "r_ear": 8,
    "l_sh": 11,
    "r_sh": 12,
    "l_el": 13,
    "r_el": 14,
    "l_wr": 15,
    "r_wr": 16,
    "l_hip": 23,
    "r_hip": 24,
    "l_kn": 25,
    "r_kn": 26,
    "l_an": 27,
    "r_an": 28,
    "l_heel": 29,
    "r_heel": 30,
    "l_foot": 31,
    "r_foot": 32,
}


def detect_cuts(frames_bgr, diff_thresh=0.22):
    """Detect shot cut frames (1-based indices where a new shot starts)."""
    cuts = [1]
    prev_hist = None
    prev_small = None
    for idx, bgr in enumerate(frames_bgr, start=1):
        small = cv2.resize(bgr, (64, 36)).astype(np.float32) / 255.0
        hsv = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
            pix_diff = float(np.mean(np.abs(small - prev_small)))
            # Cut if both histogram correlation drops sharply and pixel diff jumps
            if (1.0 - corr) > diff_thresh and pix_diff > 0.08:
                if idx - cuts[-1] >= 12:
                    cuts.append(idx)
        prev_hist = hist
        prev_small = small
    return cuts


def smooth_segment(arr, win=9, poly=2):
    """Interpolate NaNs along axis 0 and apply Savitzky-Golay filter."""
    n = arr.shape[0]
    out = arr.copy()
    for col in range(arr.shape[1]):
        y = out[:, col]
        valid = np.isfinite(y)
        if not np.any(valid):
            out[:, col] = 0.0
            continue
        if not np.all(valid):
            x = np.arange(n)
            y = np.interp(x, x[valid], y[valid])
        if n >= win:
            w = win if win % 2 == 1 else win - 1
            y = savgol_filter(y, window_length=w, polyorder=min(poly, w - 1))
        out[:, col] = y
    return out


def joint_flexion_deg(a, b, c):
    """Return flexion angle in degrees at joint b (0 = fully straight, 90 = right angle)."""
    v1 = [a[i] - b[i] for i in range(3)]
    v2 = [c[i] - b[i] for i in range(3)]
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.0
    cosv = max(-1.0, min(1.0, sum(v1[i] * v2[i] for i in range(3)) / (n1 * n2)))
    return round(180.0 - math.degrees(math.acos(cosv)), 1)


def compute_frame_joints(d2, d3):
    """Compute per-frame human-readable joint state angles & lower-body visibility."""
    eye_m = [0.5 * (d3["l_eye"][i] + d3["r_eye"][i]) for i in range(3)]
    ear_m = [0.5 * (d3["l_ear"][i] + d3["r_ear"][i]) for i in range(3)]
    de = [eye_m[i] - ear_m[i] for i in range(3)]
    gaze_pitch = round(math.degrees(math.atan2(-de[1], max(1e-5, math.hypot(de[0], de[2])))), 1)

    sh_m = [0.5 * (d3["l_sh"][i] + d3["r_sh"][i]) for i in range(3)]
    hip_m = [0.5 * (d3["l_hip"][i] + d3["r_hip"][i]) for i in range(3)]
    sp = [sh_m[i] - hip_m[i] for i in range(3)]
    torso_lean = round(math.degrees(math.atan2(math.hypot(sp[0], sp[2]), max(1e-5, -sp[1]))), 1)

    lower_vis = round(min(d2["l_kn"][3], d2["r_kn"][3], d2["l_an"][3], d2["r_an"][3]), 3)
    return {
        "l_elbow_bend": joint_flexion_deg(d3["l_sh"], d3["l_el"], d3["l_wr"]),
        "r_elbow_bend": joint_flexion_deg(d3["r_sh"], d3["r_el"], d3["r_wr"]),
        "l_knee_bend": joint_flexion_deg(d3["l_hip"], d3["l_kn"], d3["l_an"]),
        "r_knee_bend": joint_flexion_deg(d3["r_hip"], d3["r_kn"], d3["r_an"]),
        "gaze_pitch_deg": gaze_pitch,
        "torso_lean_deg": torso_lean,
        "lower_body_vis": lower_vis,
    }


def main():
    if len(sys.argv) < 3:
        print("Usage: extract_pose.py <video.mp4> <out.json> [--num-poses N]", file=sys.stderr)
        sys.exit(1)

    video_path = sys.argv[1]
    out_json = sys.argv[2]
    num_poses = 1
    if "--num-poses" in sys.argv:
        ni = sys.argv.index("--num-poses")
        if ni + 1 < len(sys.argv):
            num_poses = max(1, min(6, int(sys.argv[ni + 1])))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0

    frames_bgr = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_bgr.append(frame)
    cap.release()

    n_frames = len(frames_bgr)
    cuts = detect_cuts(frames_bgr)
    print(f"Video: {width}x{height} @ {fps:.2f}fps, {n_frames} frames, detected shot starts: {cuts}")

    # Build shot ranges (0-based inclusive-exclusive)
    seg_bounds = []
    for i, c in enumerate(cuts):
        s0 = c - 1
        s1 = (cuts[i + 1] - 1) if (i + 1 < len(cuts)) else n_frames
        seg_bounds.append((s0, s1))

    joint_names = list(JOINT_MAP.keys())
    n_j = len(joint_names)
    # Arrays: (num_poses, n_frames, n_j, 4) for 2D [u, v_blender, z_rel, vis] and 3D [x, y, z, vis]
    raw_2d = np.full((num_poses, n_frames, n_j, 4), np.nan, dtype=np.float64)
    raw_3d = np.full((num_poses, n_frames, n_j, 4), np.nan, dtype=np.float64)

    skill_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(skill_dir, "assets", "pose_landmarker_full.task")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing MediaPipe pose model: {model_path}")

    detected_counts = [0] * num_poses

    # Process each shot with a fresh PoseLandmarker VIDEO tracker so cuts don't pollute temporal smoothing
    for seg_i, (s0, s1) in enumerate(seg_bounds):
        base_opts = mp_python.BaseOptions(model_asset_path=model_path)
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        prev_centers = [None] * num_poses
        with mp_vision.PoseLandmarker.create_from_options(opts) as landmarker:
            for local_i, fi in enumerate(range(s0, s1)):
                rgb = cv2.cvtColor(frames_bgr[fi], cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round(local_i * (1000.0 / fps)))
                res = landmarker.detect_for_video(mp_img, ts_ms)
                if res.pose_landmarks and res.pose_world_landmarks:
                    dets = []
                    for k in range(len(res.pose_landmarks)):
                        l2 = res.pose_landmarks[k]
                        l3 = res.pose_world_landmarks[k]
                        cx = 0.5 * (l2[11].x + l2[12].x)
                        cy = 0.5 * (l2[11].y + l2[12].y)
                        dets.append((cx, cy, l2, l3))

                    # Stable multi-person ID assignment (initial left->right by shoulder X, then nearest-centroid matching)
                    if all(c is None for c in prev_centers):
                        dets.sort(key=lambda t: t[0])
                        assignments = [(pi, dets[pi]) for pi in range(min(num_poses, len(dets)))]
                    else:
                        used_d = set()
                        assignments = []
                        for pi in range(num_poses):
                            if prev_centers[pi] is None:
                                continue
                            px, py = prev_centers[pi]
                            best_di, best_dist = None, 1e9
                            for di, (cx, cy, _, _) in enumerate(dets):
                                if di in used_d:
                                    continue
                                dist = math.hypot(cx - px, cy - py)
                                if dist < best_dist:
                                    best_dist, best_di = dist, di
                            if best_di is not None and best_dist < 0.35:
                                used_d.add(best_di)
                                assignments.append((pi, dets[best_di]))
                        # Assign remaining unmatched detections to empty slots left->right
                        rem_d = [di for di in range(len(dets)) if di not in used_d]
                        rem_d.sort(key=lambda di: dets[di][0])
                        empty_p = [pi for pi in range(num_poses) if all(a[0] != pi for a in assignments)]
                        for pi, di in zip(empty_p, rem_d):
                            assignments.append((pi, dets[di]))

                    for pi, (cx, cy, lms2, lms3) in assignments:
                        prev_centers[pi] = (cx, cy)
                        detected_counts[pi] += 1
                        for ji, jname in enumerate(joint_names):
                            lm_id = JOINT_MAP[jname]
                            p2 = lms2[lm_id]
                            p3 = lms3[lm_id]
                            raw_2d[pi, fi, ji] = [p2.x, 1.0 - p2.y, p2.z, p2.visibility]
                            raw_3d[pi, fi, ji] = [p3.x, p3.y, p3.z, p3.visibility]

        # Smooth within this shot segment per person
        for pi in range(num_poses):
            for ji in range(n_j):
                raw_2d[pi, s0:s1, ji, :3] = smooth_segment(raw_2d[pi, s0:s1, ji, :3], win=9, poly=2)
                raw_2d[pi, s0:s1, ji, 3] = np.nan_to_num(raw_2d[pi, s0:s1, ji, 3], nan=0.0)
                raw_3d[pi, s0:s1, ji, :3] = smooth_segment(raw_3d[pi, s0:s1, ji, :3], win=9, poly=2)
                raw_3d[pi, s0:s1, ji, 3] = np.nan_to_num(raw_3d[pi, s0:s1, ji, 3], nan=0.0)

    persons_frames = []
    for pi in range(num_poses):
        p_frames = []
        for fi in range(n_frames):
            d2 = {jname: [round(float(x), 5) for x in raw_2d[pi, fi, ji]] for ji, jname in enumerate(joint_names)}
            d3 = {jname: [round(float(x), 5) for x in raw_3d[pi, fi, ji]] for ji, jname in enumerate(joint_names)}
            joints = compute_frame_joints(d2, d3)
            p_frames.append({"frame": fi + 1, "lm2d": d2, "lm3d": d3, "joints": joints})
        persons_frames.append(p_frames)

    frames_out = persons_frames[0]
    detected_count = detected_counts[0]

    # Per-shot joint-state diagnostic summary
    joint_summary = []
    for seg_i, (s0, s1) in enumerate(seg_bounds, start=1):
        seg = [frames_out[fi]["joints"] for fi in range(s0, s1)]
        if not seg:
            continue
        vis_lower = [j for j in seg if j["lower_body_vis"] >= 0.45]
        mean_gaze = sum(j["gaze_pitch_deg"] for j in seg) / len(seg)
        gaze_label = "抬头" if mean_gaze > 4.0 else ("低头" if mean_gaze < -4.0 else "平视")
        summary_item = {
            "shot": seg_i,
            "frames": [s0 + 1, s1],
            "gaze_mean_deg": round(mean_gaze, 1),
            "gaze_state": gaze_label,
            "torso_lean_mean_deg": round(sum(j["torso_lean_deg"] for j in seg) / len(seg), 1),
            "l_elbow_max_deg": max(j["l_elbow_bend"] for j in seg),
            "r_elbow_max_deg": max(j["r_elbow_bend"] for j in seg),
            "lower_body_visible_frames": len(vis_lower),
            "l_knee_max_deg": max((j["l_knee_bend"] for j in vis_lower), default=0.0),
            "r_knee_max_deg": max((j["r_knee_bend"] for j in vis_lower), default=0.0),
        }
        joint_summary.append(summary_item)
        print(
            f"  Shot {seg_i} (f{s0+1}-f{s1}): gaze={gaze_label}({summary_item['gaze_mean_deg']:+.1f}deg), "
            f"torso_lean={summary_item['torso_lean_mean_deg']:.1f}deg, "
            f"elbow_max(L={summary_item['l_elbow_max_deg']:.0f},R={summary_item['r_elbow_max_deg']:.0f}), "
            f"lower_vis_frames={summary_item['lower_body_visible_frames']}/{len(seg)} "
            f"knee_max(L={summary_item['l_knee_max_deg']:.0f},R={summary_item['r_knee_max_deg']:.0f})"
        )

    payload = {
        "video": video_path,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": n_frames,
        "shot_starts": cuts,
        "num_poses": num_poses,
        "detected_frames": detected_count,
        "detected_frames_per_person": detected_counts,
        "joint_summary": joint_summary,
        "frames": frames_out,
    }
    if num_poses > 1:
        payload["persons"] = persons_frames
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Extracted pose (num_poses={num_poses}, detected={detected_counts}/{n_frames}) -> {out_json}")


if __name__ == "__main__":
    main()
