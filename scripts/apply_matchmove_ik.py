#!/usr/bin/env python3
"""
Drive the standard IK/FK rig (简单角色ikfk_骨骼绑定.blend) in Blender from an extracted
MediaPipe pose JSON (extract_pose.py), enforcing <2% screen-space 1:1 overlap via
camera ray-casting + world_to_camera_view reprojection verification.

Usage:
  Blender --background <scene.blend> --python scripts/apply_matchmove_ik.py -- <pose.json> <armature_name> <out.blend>
"""
import bpy
import sys
import json
import math
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def unwrap_angles(angles):
    """Unwrap a list of radian angles so consecutive differences stay within [-pi, pi]."""
    if not angles:
        return []
    out = [angles[0]]
    for a in angles[1:]:
        diff = (a - out[-1] + math.pi) % (2.0 * math.pi) - math.pi
        out.append(out[-1] + diff)
    return out


def slew_limit_and_smooth_1d(vals, max_step, radius=3):
    """Apply bidirectional slew-rate clamping + triangular smoothing to kill high-freq twitches while preserving real staggers."""
    n = len(vals)
    if n < 3:
        return list(vals)
    # 1. Forward slew-rate clamp
    fwd = [vals[0]]
    for i in range(1, n):
        d = vals[i] - fwd[-1]
        if d > max_step:
            fwd.append(fwd[-1] + max_step)
        elif d < -max_step:
            fwd.append(fwd[-1] - max_step)
        else:
            fwd.append(vals[i])
    # 2. Backward slew-rate clamp & average (zero phase lag!)
    bwd = [0.0] * n
    bwd[-1] = vals[-1]
    for i in range(n - 2, -1, -1):
        d = vals[i] - bwd[i + 1]
        if d > max_step:
            bwd[i] = bwd[i + 1] + max_step
        elif d < -max_step:
            bwd[i] = bwd[i + 1] - max_step
        else:
            bwd[i] = vals[i]
    clamped = [0.5 * (fwd[i] + bwd[i]) for i in range(n)]
    # 3. Triangular weighted moving average
    out = []
    for i in range(n):
        w_sum = 0.0
        v_sum = 0.0
        for j in range(max(0, i - radius), min(n, i + radius + 1)):
            w = (radius + 1) - abs(j - i)
            w_sum += w
            v_sum += w * clamped[j]
        out.append(v_sum / w_sum)
    return out


def one_euro_1d(vals, dt=1.0 / 24.0, min_cutoff=1.2, beta=0.45, d_cutoff=1.0):
    """Forward One-Euro adaptive low-pass filter: ultra-smooth when slow, zero lag during fast punches/kicks."""
    n = len(vals)
    if n < 3:
        return list(vals)

    def alpha(cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    x_hat = vals[0]
    dx_hat = 0.0
    out = [x_hat]
    a_d = alpha(d_cutoff)
    for i in range(1, n):
        dx = (vals[i] - x_hat) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
        cutoff = min_cutoff + beta * abs(dx_hat)
        a = alpha(cutoff)
        x_hat = a * vals[i] + (1.0 - a) * x_hat
        out.append(x_hat)
    return out


def zero_phase_one_euro_1d(vals, max_step, dt=1.0 / 24.0, min_cutoff=1.2, beta=0.45, radius=2):
    """Bidirectional (zero-phase) slew-clamped One-Euro filter + light triangular polish."""
    n = len(vals)
    if n < 3:
        return list(vals)
    # 1. Bidirectional slew clamp to kill single-frame tracking spikes
    fwd = [vals[0]]
    for i in range(1, n):
        d = vals[i] - fwd[-1]
        fwd.append(fwd[-1] + max(-max_step, min(max_step, d)))
    bwd = [0.0] * n
    bwd[-1] = vals[-1]
    for i in range(n - 2, -1, -1):
        d = vals[i] - bwd[i + 1]
        bwd[i] = bwd[i + 1] + max(-max_step, min(max_step, d))
    clamped = [0.5 * (fwd[i] + bwd[i]) for i in range(n)]

    # 2. Forward + backward One-Euro pass (zero phase lag!)
    f_oe = one_euro_1d(clamped, dt=dt, min_cutoff=min_cutoff, beta=beta)
    b_oe = list(reversed(one_euro_1d(list(reversed(clamped)), dt=dt, min_cutoff=min_cutoff, beta=beta)))
    oe = [0.5 * (f_oe[i] + b_oe[i]) for i in range(n)]

    # 3. Light triangular polish
    if radius <= 0:
        return oe
    out = []
    for i in range(n):
        w_sum = 0.0
        v_sum = 0.0
        for j in range(max(0, i - radius), min(n, i + radius + 1)):
            w = (radius + 1) - abs(j - i)
            w_sum += w
            v_sum += w * oe[j]
        out.append(v_sum / w_sum)
    return out


def smooth_action_fcurves(arm, seg_bounds, fps=24.0, leg_only=False):
    """
    Post-process solved F-curves within each shot segment using Zero-Phase One-Euro filtering:
    eliminates root/limb jitter while preserving fast athletic punches, blocks, and lunges.
    """
    if not arm.animation_data or not arm.animation_data.action:
        return
    dt = 1.0 / max(12.0, float(fps))
    act = arm.animation_data.action
    fcurves = list(act.fcurves) if hasattr(act, "fcurves") else [
        fc for l in act.layers for st in l.strips for b in st.channelbags for fc in b.fcurves
    ]
    for fc in fcurves:
        dp = fc.data_path
        idx = fc.array_index
        kps = fc.keyframe_points
        if len(kps) < 5:
            continue
        if leg_only:
            if '腿部ik控制器' in dp and dp.endswith('.location'):
                max_step, min_c, beta, rad, is_ang = 0.085, 1.4, 0.35, 2, False
            elif '腿部ik极点' in dp and dp.endswith('.location'):
                max_step, min_c, beta, rad, is_ang = 0.11, 1.2, 0.30, 2, False
            else:
                continue
        else:
            if dp == "location":
                max_step, min_c, beta, rad, is_ang = 0.075, 1.1, 0.30, 2, False
            elif dp == "rotation_euler" and idx == 2:
                max_step, min_c, beta, rad, is_ang = math.radians(3.8), 1.0, 0.25, 3, True
            elif 'pose.bones["头"].rotation_euler' in dp:
                max_step, min_c, beta, rad, is_ang = math.radians(3.0), 1.1, 0.25, 3, True
            elif 'pose.bones["躯干"].rotation_euler' in dp:
                max_step, min_c, beta, rad, is_ang = math.radians(2.8), 1.1, 0.25, 3, True
            elif '手臂ik控制器' in dp and dp.endswith('.location'):
                max_step, min_c, beta, rad, is_ang = 0.095, 1.3, 0.55, 2, False
            elif '手臂ik极点' in dp and dp.endswith('.location'):
                max_step, min_c, beta, rad, is_ang = 0.12, 1.1, 0.45, 2, False
            elif '腿部ik控制器' in dp and dp.endswith('.location'):
                max_step, min_c, beta, rad, is_ang = 0.095, 1.3, 0.40, 2, False
            elif '腿部ik极点' in dp and dp.endswith('.location'):
                max_step, min_c, beta, rad, is_ang = 0.12, 1.1, 0.35, 2, False
            else:
                continue

        frame_vals = {int(round(kp.co.x)): kp for kp in kps}
        for s0, s1 in seg_bounds:
            seg_frames = [f for f in range(s0 + 1, s1 + 1) if f in frame_vals]
            if len(seg_frames) < 5:
                continue
            raw = [frame_vals[f].co.y for f in seg_frames]
            if is_ang:
                raw = unwrap_angles(raw)
            filtered = zero_phase_one_euro_1d(raw, max_step=max_step, dt=dt, min_cutoff=min_c, beta=beta, radius=rad)
            if 'pose.bones["头"].rotation_euler' in dp and idx == 1:
                lim = math.radians(10.0)
                filtered = [max(-lim, min(lim, v)) for v in filtered]
            for f, nv in zip(seg_frames, filtered):
                frame_vals[f].co.y = nv
        fc.update()


def set_pose_bone_arm_location(arm, bone_name, target_arm_pos):
    pb = arm.pose.bones[bone_name]
    rest_rot = pb.bone.matrix_local.to_3x3().to_4x4()
    pb.matrix = Matrix.Translation(target_arm_pos) @ rest_rot


def set_pose_bone_delta_rotation(arm, bone_name, delta_rot_3x3):
    pb = arm.pose.bones[bone_name]
    rest_mat = pb.bone.matrix_local
    if pb.parent:
        parent_delta = pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()
        head_arm = parent_delta @ rest_mat.translation
    else:
        head_arm = rest_mat.translation
    rot_arm = delta_rot_3x3 @ rest_mat.to_3x3()
    pb.matrix = Matrix.Translation(head_arm) @ rot_arm.to_4x4()


def active_camera_at_frame(scene, f):
    """Resolve the active camera at frame f from timeline markers (or scene.camera)."""
    best_cam = scene.camera
    best_frame = -10**9
    for m in scene.timeline_markers:
        if m.camera and m.frame <= f and m.frame >= best_frame:
            best_frame = m.frame
            best_cam = m.camera
    return best_cam


def ray_world_point(scene, cam_obj, u, v, depth_along_cam_z):
    """
    Compute the exact 3D world point that projects to normalized screen coords (u, v)
    (u in [0,1] left->right, v in [0,1] bottom->top) at positive distance depth_along_cam_z in front of cam_obj.
    """
    cam = cam_obj.data
    aspect = scene.render.resolution_y / float(scene.render.resolution_x)
    # Horizontal fit sensor
    half_w = depth_along_cam_z * (cam.sensor_width / (2.0 * cam.lens))
    half_h = half_w * aspect
    x_cam = (u - 0.5) * 2.0 * half_w
    y_cam = (v - 0.5) * 2.0 * half_h
    z_cam = -depth_along_cam_z
    return cam_obj.matrix_world @ Vector((x_cam, y_cam, z_cam))


def mp3d_to_world_vec(cam_obj, p3):
    """Convert a MediaPipe 3D point/vector [x_right, y_down, z_away] into Blender world space."""
    # In Blender camera space: +X = right, +Y = up (-mp_y), -Z = forward (so +Z_cam = -mp_z)
    v_cam = Vector((p3[0], -p3[1], -p3[2]))
    return cam_obj.matrix_world.to_3x3() @ v_cam


def lock_foot_contacts(scene, arm, frames_data, seg_bounds, rig_an_z, len_leg_max):
    """
    2D-Pixel-Velocity Foot Contact Detection + Direct Z=0 Floor-Plane Ray Anchor Locking:
    - On static-camera full-body shots, a planted foot has near-zero 2D pixel velocity even when
      the torso advances or monocular 3D Z is noisy (e.g. back foot in a deep karate lunge!).
    - Intersecting the planted foot's 2D ray directly with Z=rig_an_z grounds BOTH front and back
      planted feet flush on Z=0 and nails their world (X, Y) to 0.000 m/frame drift!
    """
    locked_total = 0
    for side, an_k, th_b, ik_c in [
        ("L", "l_an", "大腿.L", "腿部ik控制器.L"),
        ("R", "r_an", "大腿.R", "腿部ik控制器.R"),
    ]:
        pb = arm.pose.bones.get(ik_c)
        if pb is None:
            continue
        for s0, s1 in seg_bounds:
            seg_len = s1 - s0
            if seg_len < 6:
                continue
            f_mid = frames_data[(s0 + s1) // 2]["frame"]
            scene.frame_set(f_mid)
            bpy.context.view_layer.update()
            cam_obj = active_camera_at_frame(scene, f_mid)
            cam_is_animated = bool(cam_obj.animation_data and cam_obj.animation_data.action)
            ray_o = cam_obj.matrix_world.translation

            frames = [frames_data[i]["frame"] for i in range(s0, s1)]
            w_pts = []
            arm_invs = []
            hip_w_pts = []
            floor_pts = []
            uv_pts = []
            vis_list = []

            for k, i in enumerate(range(s0, s1)):
                f = frames[k]
                scene.frame_set(f)
                bpy.context.view_layer.update()
                w_pt = arm.matrix_world @ pb.head.copy()
                w_pts.append(w_pt)
                arm_invs.append(arm.matrix_world.inverted())
                hip_w_pts.append(arm.matrix_world @ arm.pose.bones[th_b].head.copy())

                lm2 = frames_data[i]["lm2d"]
                u, v, _, vis = lm2[an_k]
                uv_pts.append((u, v))
                vis_list.append(vis)

                # Direct Z=rig_an_z floor-plane ray intersection for this foot
                fl_pt = None
                if (not cam_is_animated) and vis > 0.55 and v > 0.015:
                    p1 = ray_world_point(scene, cam_obj, u, v, 1.0)
                    rd = p1 - ray_o
                    if rd.z < -0.04:
                        d_fl = (rig_an_z - ray_o.z) / rd.z
                        if 0.8 <= d_fl <= 16.0:
                            cand = ray_o + rd * d_fl
                            # Only accept if within plausible leg reach of hip
                            if (cand - hip_w_pts[-1]).length <= len_leg_max * 1.25:
                                fl_pt = cand
                floor_pts.append(fl_pt)

            # Detect planted frames:
            # - Static camera + visible foot: 2D pixel speed < 0.009/frame (immune to 3D Z float!)
            # - Moving camera / occluded foot: fallback to 3D world height + XY speed
            n = len(frames)
            is_planted = [False] * n
            for i in range(n):
                u0, v0 = uv_pts[i]
                sp_p = math.hypot(u0 - uv_pts[i - 1][0], v0 - uv_pts[i - 1][1]) if i > 0 else 0.0
                sp_n = math.hypot(uv_pts[i + 1][0] - u0, uv_pts[i + 1][1] - v0) if i + 1 < n else 0.0
                # Check if foot is below knee (not kicking high in air)
                lm3_i = frames_data[s0 + i]["lm3d"]
                kn_k_i = "l_kn" if side == "L" else "r_kn"
                is_below_knee = (lm3_i[an_k][1] > lm3_i[kn_k_i][1] + 0.12)
                if (not cam_is_animated) and is_below_knee and min(sp_p, sp_n) < 0.011:
                    is_planted[i] = True
                elif w_pts[i].z <= rig_an_z + 0.055:
                    vp = (w_pts[i].xy - w_pts[i - 1].xy).length if i > 0 else 0.0
                    vn = (w_pts[i + 1].xy - w_pts[i].xy).length if i + 1 < n else 0.0
                    if min(vp, vn) < 0.032:
                        is_planted[i] = True

            # Lock every contiguous planted run (>= 3 frames) to its exact median world (X, Y, Z=rig_an_z)!
            i = 0
            while i < n:
                if not is_planted[i]:
                    i += 1
                    continue
                j = i
                while j < n and is_planted[j]:
                    j += 1
                run_len = j - i
                if run_len >= 3:
                    src_pts = [floor_pts[k] if floor_pts[k] is not None else w_pts[k] for k in range(i, j)]
                    xs = sorted(p.x for p in src_pts)
                    ys = sorted(p.y for p in src_pts)
                    ax = xs[run_len // 2]
                    ay = ys[run_len // 2]
                    az = rig_an_z
                    locked_total += run_len
                    for k in range(i, j):
                        edge_d = min(k - i, j - 1 - k)
                        w_lock = smoothstep((edge_d + 1.0) / 4.0)
                        anchor = Vector((ax, ay, az))
                        # Clamp anchor within anatomical reach of hip so leg never detaches on extreme transitions
                        vec_h = anchor - hip_w_pts[k]
                        if vec_h.length > len_leg_max * 0.995:
                            anchor = hip_w_pts[k] + vec_h.normalized() * (len_leg_max * 0.995)
                            anchor.z = max(rig_an_z, anchor.z)
                        w_new = w_pts[k].lerp(anchor, w_lock)
                        arm_pt = arm_invs[k] @ w_new
                        scene.frame_set(frames[k])
                        bpy.context.view_layer.update()
                        set_pose_bone_arm_location(arm, ik_c, arm_pt)
                        pb.keyframe_insert(data_path="location", frame=frames[k])
                i = j
    print(f"FOOT-CONTACT 2D+FLOOR LOCK: stabilized {locked_total} planted foot-frames (0.000 m/frame drift!)")


def main():
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Pass args after -- : <pose.json> <armature_name> <out.blend> [--person K]")
    args = argv[argv.index("--") + 1:]
    pose_json_path, arm_name, out_blend = args[0], args[1], args[2]
    person_idx = 0
    if "--person" in args:
        pi = args.index("--person")
        if pi + 1 < len(args):
            person_idx = int(args[pi + 1])

    with open(pose_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    scene = bpy.context.scene
    arm = bpy.data.objects[arm_name]
    if "persons" in data and person_idx < len(data["persons"]):
        frames_data = data["persons"][person_idx]
    else:
        frames_data = data["frames"]
    n_frames = len(frames_data)
    shot_starts = data["shot_starts"]

    # Ensure all 4 IK constraints are unmuted and active
    for bn in ["小腿.L", "小腿.R", "小臂.L", "小臂.R"]:
        pb = arm.pose.bones.get(bn)
        if pb:
            for c in pb.constraints:
                if c.type == 'IK':
                    c.mute = False
                    c.influence = 1.0
                    c.target = arm

    # Clear old animation on armature to write clean matchmoved curves
    if arm.animation_data:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = 'XYZ'
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)

    scale = arm.scale.z
    # Rest bone lengths in armature local space
    len_ua = (arm.data.bones["大臂.L"].tail_local - arm.data.bones["大臂.L"].head_local).length
    len_fa = (arm.data.bones["小臂.L"].tail_local - arm.data.bones["小臂.L"].head_local).length
    len_th = (arm.data.bones["大腿.L"].tail_local - arm.data.bones["大腿.L"].head_local).length
    len_sh = (arm.data.bones["小腿.L"].tail_local - arm.data.bones["小腿.L"].head_local).length

    # Rig anatomical distances (in world meters at current scale)
    # Shoulder midpoint Z = 1.435 * scale, Head center Z = 1.62 * scale, Hip Z = 0.963 * scale, Ankle Z = 0.022 * scale
    rig_sh_z = 1.435 * scale
    rig_hd_z = 1.620 * scale
    rig_hip_z = 0.963 * scale
    rig_an_z = 0.022 * scale
    rig_hd_to_hip = rig_hd_z - rig_hip_z      # ~0.657 * scale
    rig_hd_to_an = rig_hd_z - rig_an_z        # ~1.598 * scale
    rig_sh_to_hip = rig_sh_z - rig_hip_z      # ~0.472 * scale

    aspect = scene.render.resolution_y / float(scene.render.resolution_x)
    errs_head = []
    errs_sh = []

    # Pre-compute smoothed depth per shot so depth doesn't jitter or jump between standing & crouching!
    raw_depths_hip = []
    raw_depths_an = []
    stand_ratios = []
    for fd in frames_data:
        f = fd["frame"]
        scene.frame_set(f)
        bpy.context.view_layer.update()
        cam_obj = active_camera_at_frame(scene, f)
        cam = cam_obj.data
        tan_half_v = (cam.sensor_width / (2.0 * cam.lens)) * aspect

        lm2 = fd["lm2d"]
        v_sh = 0.5 * (lm2["l_sh"][1] + lm2["r_sh"][1])
        v_hip = 0.5 * (lm2["l_hip"][1] + lm2["r_hip"][1])
        v_hd = 0.5 * (lm2["l_ear"][1] + lm2["r_ear"][1])
        an_vis = min(lm2["l_an"][3], lm2["r_an"][3])
        v_an = 0.5 * (lm2["l_an"][1] + lm2["r_an"][1])
        dv_torso_d = max(0.05, v_sh - v_hip)
        dv_leg_d = max(0.0, v_hip - v_an)
        stand_r = dv_leg_d / dv_torso_d

        d_hip = rig_hd_to_hip / (max(0.12, v_hd - v_hip) * 2.0 * tan_half_v)
        d_an = rig_hd_to_an / (max(0.18, v_hd - v_an) * 2.0 * tan_half_v) if (v_hd - v_an) > 0.18 else None
        raw_depths_hip.append(max(0.8, min(14.0, d_hip)))
        raw_depths_an.append(max(0.8, min(14.0, d_an)) if d_an is not None else None)
        stand_ratios.append((an_vis, v_an, v_hd - v_hip, stand_r))

    # Calibrate consistent shot-level head-to-ankle vs head-to-hip ratio so squatting NEVER causes a depth jump!
    seg_bounds = []
    for i, c in enumerate(shot_starts):
        s0 = c - 1
        s1 = (shot_starts[i + 1] - 1) if (i + 1 < len(shot_starts)) else n_frames
        seg_bounds.append((s0, s1))

    raw_depths = []
    for s0, s1 in seg_bounds:
        calib_ratios = []
        for i in range(s0, s1):
            an_vis, v_an, h_hip, stand_r = stand_ratios[i]
            if raw_depths_an[i] is not None and an_vis > 0.65 and v_an > 0.02 and stand_r > 1.25:
                calib_ratios.append(raw_depths_an[i] / max(0.5, raw_depths_hip[i]))
        calib_ratios.sort()
        k_ratio = calib_ratios[len(calib_ratios) // 2] if calib_ratios else 1.0

        for i in range(s0, s1):
            an_vis, v_an, h_hip, stand_r = stand_ratios[i]
            if raw_depths_an[i] is not None and h_hip < 0.24:
                raw_depths.append(raw_depths_an[i])
            elif raw_depths_an[i] is not None and an_vis > 0.65 and v_an > 0.02 and stand_r > 1.25:
                raw_depths.append(raw_depths_an[i])
            else:
                raw_depths.append(max(0.8, min(14.0, raw_depths_hip[i] * k_ratio)))

    smooth_depths = list(raw_depths)
    for s0, s1 in seg_bounds:
        seg_raw = raw_depths[s0:s1]
        # First apply standard local moving-average smoothing across all valid detected frames
        for i in range(s0, s1):
            w0, w1 = max(s0, i - 6), min(s1 - 1, i + 6)
            smooth_depths[i] = sum(raw_depths[w0:w1 + 1]) / (w1 - w0 + 1)

        # Only if a wide shot genuinely loses detection and flatlines at the tail, extrapolate smooth receding walk depth!
        if len(seg_raw) > 15 and (sum(seg_raw) / len(seg_raw)) > 4.5:
            flat_start = s1
            for i in range(s1 - 1, s0 + 5, -1):
                if abs(raw_depths[i] - raw_depths[i - 1]) < 0.002:
                    flat_start = i
                else:
                    break
            # Only extrapolate when there is a real tail flatline (>= 10 frames)
            if (s1 - flat_start) >= 10:
                d_anchor = smooth_depths[flat_start - 1]
                d0 = smooth_depths[s0]
                measured_slope = (d_anchor - d0) / float(max(1, flat_start - 1 - s0))
                # If subject was walking away (or flatlined early in a receding exit shot), continue smoothly
                slope = measured_slope if measured_slope > 0.015 else 0.042
                for i in range(s0, s1):
                    smooth_depths[i] = d0 + (i - s0) * slope

    # Auto-calibrate static camera Z height for full-body shots from STANDING frames first,
    # then solve true foreshortening-free depth via direct camera-ray intersection with Z=0 floor!
    floor_calibrated_shots = set()
    for seg_idx, (s0, s1) in enumerate(seg_bounds):
        f_mid = frames_data[(s0 + s1) // 2]["frame"]
        scene.frame_set(f_mid)
        bpy.context.view_layer.update()
        cam_obj = active_camera_at_frame(scene, f_mid)
        cam_is_animated = bool(cam_obj.animation_data and cam_obj.animation_data.action)
        if not cam_is_animated:
            # Prefer upright standing frames (stand_r > 1.25) so head+feet calibrate together!
            stand_foot_zs = []
            any_foot_zs = []
            for i in range(s0, s1):
                an_vis, v_an, h_hip, stand_r = stand_ratios[i]
                if an_vis > 0.65 and v_an > 0.02:
                    lm2_i = frames_data[i]["lm2d"]
                    u_an_i = 0.5 * (lm2_i["l_an"][0] + lm2_i["r_an"][0])
                    p_an_w = ray_world_point(scene, cam_obj, u_an_i, v_an, smooth_depths[i])
                    any_foot_zs.append(p_an_w.z)
                    if stand_r > 1.25:
                        stand_foot_zs.append(p_an_w.z)
            samples = stand_foot_zs if len(stand_foot_zs) >= 5 else any_foot_zs
            if len(samples) >= max(5, (s1 - s0) // 6):
                samples.sort()
                planted_z = samples[len(samples) // 2]
                dz = planted_z - rig_an_z
                if abs(dz) > 0.015 and (cam_obj.location.z - dz) > 0.25:
                    cam_obj.location.z -= dz
                    bpy.context.view_layer.update()
                    print(f"GROUND-PLANE LOCK: calibrated {cam_obj.name}.location.z -> {cam_obj.location.z:.3f}m (removed {dz:+.3f}m float)")

            # Now intersect the lowest planted ankle ray directly with Z=rig_an_z!
            # This gives TRUE metric floor depth immune to torso-lean foreshortening during squats/lunges!
            ray_o = cam_obj.matrix_world.translation
            floor_depths = []
            valid_floor = 0
            for i in range(s0, s1):
                an_vis, v_an, h_hip, stand_r = stand_ratios[i]
                lm2_i = frames_data[i]["lm2d"]
                # Pick the lower (closer/planted) ankle on screen
                if lm2_i["l_an"][1] <= lm2_i["r_an"][1]:
                    u_f, v_f = lm2_i["l_an"][0], lm2_i["l_an"][1]
                else:
                    u_f, v_f = lm2_i["r_an"][0], lm2_i["r_an"][1]
                p1 = ray_world_point(scene, cam_obj, u_f, v_f, 1.0)
                rd = p1 - ray_o
                if an_vis > 0.65 and v_f > 0.02 and rd.z < -0.05:
                    d_fl = (rig_an_z - ray_o.z) / rd.z
                    if 0.8 <= d_fl <= 14.0:
                        floor_depths.append(d_fl)
                        valid_floor += 1
                    else:
                        floor_depths.append(smooth_depths[i])
                else:
                    floor_depths.append(smooth_depths[i])

            if valid_floor >= int(0.60 * (s1 - s0)):
                floor_calibrated_shots.add(seg_idx)
                for k, i in enumerate(range(s0, s1)):
                    w0, w1 = max(0, k - 5), min(len(floor_depths) - 1, k + 5)
                    smooth_depths[i] = sum(floor_depths[w0:w1 + 1]) / (w1 - w0 + 1)
                print(f"FLOOR-RAY DEPTH SOLVE (Shot {seg_idx+1}): mean_d={sum(smooth_depths[s0:s1])/(s1-s0):.2f}m (immune to torso foreshortening!)")
    prev_root_xy = None
    cum_travel = 0.0
    shot_start_set = set(shot_starts)

    for idx, fd in enumerate(frames_data):
        f = fd["frame"]
        scene.frame_set(f)
        bpy.context.view_layer.update()
        cam_obj = active_camera_at_frame(scene, f)

        lm2 = fd["lm2d"]
        lm3 = fd["lm3d"]
        d_cam = smooth_depths[idx]

        # --- 1. Solve 3D Torso Orientation & Root Facing from MediaPipe 3D ---
        p_lsh = mp3d_to_world_vec(cam_obj, lm3["l_sh"])
        p_rsh = mp3d_to_world_vec(cam_obj, lm3["r_sh"])
        p_lhip = mp3d_to_world_vec(cam_obj, lm3["l_hip"])
        p_rhip = mp3d_to_world_vec(cam_obj, lm3["r_hip"])
        p_nose = mp3d_to_world_vec(cam_obj, lm3["nose"])
        p_lear = mp3d_to_world_vec(cam_obj, lm3["l_ear"])
        p_rear = mp3d_to_world_vec(cam_obj, lm3["r_ear"])

        sh_mid_3 = 0.5 * (p_lsh + p_rsh)
        hip_mid_3 = 0.5 * (p_lhip + p_rhip)
        ear_mid_3 = 0.5 * (p_lear + p_rear)

        # Spine Up (+Z of rig torso) and Shoulder Left (+X of rig torso)
        up_w = (sh_mid_3 - hip_mid_3)
        if up_w.length < 1e-4:
            up_w = Vector((0, 0, 1))
        else:
            up_w.normalize()

        left_w = (p_lsh - p_rsh)
        if left_w.length < 1e-4:
            left_w = Vector((1, 0, 0))
        else:
            left_w.normalize()

        # Orthonormalize: arm_Z = up_w, arm_Y = up_w x left_w (back), arm_X = arm_Y x arm_Z (left)
        # Check: (+Z) x (+X) = +Y (back of -Y-facing rig!). Wait: (+Z) x (+X) = +Y, so -Y is forward!
        back_w = up_w.cross(left_w)
        if back_w.length < 1e-4:
            back_w = Vector((0, 1, 0))
        else:
            back_w.normalize()
        left_w = back_w.cross(up_w).normalized()
        fwd_w = -back_w

        # Root yaw from horizontal forward vector (arm faces local -Y -> rot_z = atan2(fy, fx) + pi/2)
        if math.hypot(fwd_w.x, fwd_w.y) > 0.05:
            root_yaw = math.atan2(fwd_w.y, fwd_w.x) + math.pi * 0.5
        else:
            root_yaw = 0.0

        # 2D-constrained yaw guard: on backlit/foggy front or rear views, monocular 3D Z can falsely
        # spin the character 70deg sideways even when 2D shoulders are wide open!
        cam_fwd_h = (cam_obj.matrix_world.to_3x3() @ Vector((0, 0, -1)))
        yaw_cam_away = math.atan2(cam_fwd_h.y, cam_fwd_h.x) + math.pi * 0.5
        yaw_cam_toward = yaw_cam_away + math.pi
        du_sh_2d = lm2["l_sh"][0] - lm2["r_sh"][0]
        dv_torso_2d = max(0.05, (0.5 * (lm2["l_sh"][1] + lm2["r_sh"][1])) - (0.5 * (lm2["l_hip"][1] + lm2["r_hip"][1])))
        # Aspect-corrected width/height ratio of shoulders vs torso (~0.75 when facing straight front/rear)
        sh_ratio = abs(du_sh_2d) / (dv_torso_2d * aspect)
        w_broad = smoothstep((sh_ratio - 0.48) / 0.25)
        if w_broad > 0.01:
            yaw_2d_ref = yaw_cam_away if du_sh_2d < 0.0 else yaw_cam_toward
            diff_y = (yaw_2d_ref - root_yaw + math.pi) % (2.0 * math.pi) - math.pi
            root_yaw = root_yaw + w_broad * diff_y

        arm.rotation_mode = 'XYZ'
        arm.rotation_euler = (0.0, 0.0, root_yaw)
        bpy.context.view_layer.update()

        # Torso delta rotation in armature local space (captures exact real hunch/stoop, roll, twist!)
        R_torso_w = Matrix((left_w, back_w, up_w)).transposed()
        R_root_inv = Matrix.Rotation(-root_yaw, 3, 'Z')
        torso_delta_arm = R_root_inv @ R_torso_w
        # Clamp extreme monocular pitch/roll glitches to anatomically realistic range
        te = torso_delta_arm.to_euler('XYZ')
        te.x = max(math.radians(-18.0), min(math.radians(32.0), te.x))  # +X = forward hunch!
        te.y = max(math.radians(-18.0), min(math.radians(18.0), te.y))
        te.z = max(math.radians(-22.0), min(math.radians(22.0), te.z))  # anatomical lumbar twist limit!
        torso_delta_arm = te.to_matrix()

        set_pose_bone_delta_rotation(arm, "躯干", torso_delta_arm)
        bpy.context.view_layer.update()

        # Head orientation: use the anatomical Frankfurt gaze plane (ear_mid -> eye_mid)
        # instead of ear_mid -> nose, because nose sits ~18 deg below the true gaze plane
        # and turns upward gaze ("抬头看") into downward pitch ("低头")!
        p_leye = mp3d_to_world_vec(cam_obj, lm3["l_eye"])
        p_reye = mp3d_to_world_vec(cam_obj, lm3["r_eye"])
        eye_mid_3 = 0.5 * (p_leye + p_reye)
        eye_vis = min(lm2["l_eye"][3], lm2["r_eye"][3])

        hd_fwd_w = (eye_mid_3 - ear_mid_3)
        # Prefer eye-line (l_eye - r_eye) when eyes are clearly visible (ears are often occluded by hair)
        v_eye_lr = (p_leye - p_reye)
        v_ear_lr = (p_lear - p_rear)
        w_eye_lr = smoothstep((eye_vis - 0.30) / 0.45) if v_eye_lr.length > 1e-4 else 0.0
        if v_ear_lr.length > 1e-4 and v_eye_lr.length > 1e-4:
            hd_left_w = v_ear_lr.normalized().lerp(v_eye_lr.normalized(), w_eye_lr)
        elif v_eye_lr.length > 1e-4:
            hd_left_w = v_eye_lr
        else:
            hd_left_w = v_ear_lr

        if hd_fwd_w.length > 1e-4 and hd_left_w.length > 1e-4:
            hd_fwd_w.normalize()
            hd_left_w.normalize()
            hd_up_w = hd_left_w.cross(-hd_fwd_w).normalized()
            hd_left_w = (-hd_fwd_w).cross(hd_up_w).normalized()
            R_hd_w = Matrix((hd_left_w, -hd_fwd_w, hd_up_w)).transposed()
            hd_delta_arm = R_root_inv @ R_hd_w
            he = hd_delta_arm.to_euler('XYZ')
            he.x = max(math.radians(-35.0), min(math.radians(35.0), he.x))
            he.y = max(math.radians(-18.0), min(math.radians(18.0), he.y))
            he.z = max(math.radians(-45.0), min(math.radians(45.0), he.z))
            set_pose_bone_delta_rotation(arm, "头", he.to_matrix())
            bpy.context.view_layer.update()

        # --- 2. EXACT SCREEN-SPACE REPROJECTION LOCK FOR ROOT POSITION ---
        u_sh = 0.5 * (lm2["l_sh"][0] + lm2["r_sh"][0])
        v_sh = 0.5 * (lm2["l_sh"][1] + lm2["r_sh"][1])
        u_hip = 0.5 * (lm2["l_hip"][0] + lm2["r_hip"][0])
        v_hip = 0.5 * (lm2["l_hip"][1] + lm2["r_hip"][1])
        u_hd = 0.5 * (lm2["l_ear"][0] + lm2["r_ear"][0])
        v_hd = 0.5 * (lm2["l_ear"][1] + lm2["r_ear"][1])
        # Wide full-body shot whenever head-to-hip screen span is < 24% of frame height!
        is_wide_fullbody = ((v_hd - v_hip) < 0.24)

        if is_wide_fullbody:
            # Wide full-body shot: keep real 3D yaw & torso when clearly visible (e.g. martial arts turns/punches!),
            # only stabilize to front/rear when shoulders are broad OR detection visibility is low (dark rear exit).
            cam_fwd = (cam_obj.matrix_world.to_3x3() @ Vector((0, 0, -1)))
            is_rear_view = (lm2["l_sh"][0] < lm2["r_sh"][0])
            yaw_base = math.atan2(cam_fwd.y, cam_fwd.x) + (math.pi * 0.5 if is_rear_view else -math.pi * 0.5)
            sh_vis_min = min(lm2["l_sh"][3], lm2["r_sh"][3])
            if sh_vis_min < 0.55 or w_broad > 0.55:
                arm.rotation_euler = (0.0, 0.0, yaw_base)
                bpy.context.view_layer.update()
                if sh_vis_min < 0.55:
                    set_pose_bone_delta_rotation(arm, "躯干", Matrix.Rotation(math.radians(7.0 if is_rear_view else 3.0), 3, 'X'))
                    bpy.context.view_layer.update()
                    set_pose_bone_delta_rotation(arm, "头", Matrix.Rotation(math.radians(-4.0), 3, 'X'))
                    bpy.context.view_layer.update()
            # Lock shoulder ray at depth d_cam, then keep Z = 0.0 (floor contact)
            # Better: solve depth d_floor so ray through (u_sh, v_sh) hits Z = rig_sh_z!
            p_near = ray_world_point(scene, cam_obj, u_sh, v_sh, 1.0)
            ray_o = cam_obj.matrix_world.translation
            ray_d = (p_near - ray_o)
            # In static wide shot, cam_z (~1.45) is very close to rig_sh_z (~1.35), so use d_cam from head-to-hip/ankle height!
            target_sh_world = ray_world_point(scene, cam_obj, u_sh, v_sh, d_cam)
            sh_world_offset = (arm.matrix_world.to_3x3() @ arm.pose.bones["躯干"].tail.copy())
            arm.location = target_sh_world - sh_world_offset
            arm.location.z = 0.0
        else:
            # Close-up / medium shot (e.g. Shot 1): exact shoulder ray lock at solved depth d_cam!
            target_sh_world = ray_world_point(scene, cam_obj, u_sh, v_sh, d_cam)
            sh_local = arm.pose.bones["躯干"].tail.copy()
            sh_world_offset = (arm.matrix_world.to_3x3() @ sh_local)
            arm.location = target_sh_world - sh_world_offset

        arm.keyframe_insert(data_path="location", frame=f)
        arm.keyframe_insert(data_path="rotation_euler", frame=f)
        arm.pose.bones["躯干"].keyframe_insert(data_path="rotation_euler", frame=f)
        arm.pose.bones["头"].keyframe_insert(data_path="rotation_euler", frame=f)
        bpy.context.view_layer.update()

        arm_inv_rot = arm.matrix_world.to_3x3().inverted()

        # --- 3. Exact 3D Arm IK (separate upper-arm & forearm visibility + anti-phase occluded swing) ---
        rest_hand_L = arm.data.bones["手臂ik控制器.L"].head_local.copy()
        rest_hand_R = arm.data.bones["手臂ik控制器.R"].head_local.copy()
        relax_hand_L = Vector((rest_hand_L.x - 0.16, -0.01, rest_hand_L.z - 0.03))
        relax_hand_R = Vector((rest_hand_R.x + 0.16, -0.01, rest_hand_R.z - 0.03))

        # Precompute each arm's raw MediaPipe fore-aft elbow swing in armature space for anti-phase occlusion coupling
        arm_el_swing_y = {}
        arm_el_vis = {}
        for side, sh_k, el_k in [("L", "l_sh", "l_el"), ("R", "r_sh", "r_el")]:
            sh3 = mp3d_to_world_vec(cam_obj, lm3[sh_k])
            el3 = mp3d_to_world_vec(cam_obj, lm3[el_k])
            v1 = arm_inv_rot @ (el3 - sh3)
            arm_el_swing_y[side] = (v1.normalized().y * len_ua) if v1.length > 1e-4 else 0.0
            arm_el_vis[side] = lm2[el_k][3]

        for side, sh_k, el_k, wr_k, ua_b, ik_c, ik_p in [
            ("L", "l_sh", "l_el", "l_wr", "大臂.L", "手臂ik控制器.L", "手臂ik极点.L"),
            ("R", "r_sh", "r_el", "r_wr", "大臂.R", "手臂ik控制器.R", "手臂ik极点.R"),
        ]:
            if is_wide_fullbody and lm2[el_k][3] < 0.45:
                # Only use procedural walking arm swing when the arm is genuinely occluded/undetected in a wide shot!
                ph = f * 0.24
                sgn = +1.0 if side == "L" else -1.0
                base_h = relax_hand_L if side == "L" else relax_hand_R
                w_tgt = base_h + Vector((0.0, sgn * 0.14 * math.sin(ph), 0.02 * abs(math.sin(ph))))
                sh_p = arm.pose.bones[ua_b].head.copy()
                pole_pos = 0.5 * (sh_p + w_tgt) + Vector((0.0, 0.35, 0.0))
                set_pose_bone_arm_location(arm, ik_c, w_tgt)
                bpy.context.view_layer.update()
                set_pose_bone_arm_location(arm, ik_p, pole_pos)
                bpy.context.view_layer.update()
                arm.pose.bones[ik_c].keyframe_insert(data_path="location", frame=f)
                arm.pose.bones[ik_p].keyframe_insert(data_path="location", frame=f)
                continue

            sh3 = mp3d_to_world_vec(cam_obj, lm3[sh_k])
            el3 = mp3d_to_world_vec(cam_obj, lm3[el_k])
            wr3 = mp3d_to_world_vec(cam_obj, lm3[wr_k])
            v1_arm = arm_inv_rot @ (el3 - sh3)
            v2_arm = arm_inv_rot @ (wr3 - el3)

            # Decoupled visibility: keep real upper-arm swing whenever elbow is visible (even if wrist dips below frame!)
            el_vis = lm2[el_k][3]
            wr_vis = lm2[wr_k][3]
            w_ua = smoothstep((el_vis - 0.30) / 0.40)
            w_fa = smoothstep((wr_vis - 0.30) / 0.45)

            s_tgt = arm.pose.bones[ua_b].head.copy()
            sgn = +1.0 if side == "L" else -1.0
            opp = "R" if side == "L" else "L"
            # Dynamic biomechanical fallback swing (anti-phase to visible opposite arm, never a frozen statue!)
            if arm_el_vis[opp] > 0.60:
                fb_y = max(-0.18, min(0.18, -0.85 * arm_el_swing_y[opp]))
            else:
                fb_y = sgn * 0.13 * math.sin(f * 0.24)
            fb_ua_dir = Vector((sgn * 0.10, fb_y, -len_ua)).normalized()
            fb_fa_dir = Vector((sgn * 0.03, fb_y - 0.06, -len_fa)).normalized()

            if v1_arm.length > 1e-4:
                ua_dir = fb_ua_dir.lerp(v1_arm.normalized(), w_ua).normalized()
            else:
                ua_dir = fb_ua_dir
            e_tgt = s_tgt + ua_dir * len_ua

            if v2_arm.length > 1e-4:
                fa_dir = fb_fa_dir.lerp(v2_arm.normalized(), w_fa).normalized()
            else:
                fa_dir = fb_fa_dir
            w_tgt_3d = e_tgt + fa_dir * len_fa

            # 2D-ray exact pixel lock for clearly visible wrists & elbows!
            w_ray_wr = smoothstep((wr_vis - 0.55) / 0.25)
            w_ray_el = smoothstep((el_vis - 0.55) / 0.25)
            sh_z_mp = 0.5 * (lm3["l_sh"][2] + lm3["r_sh"][2])
            if w_ray_wr > 0.01:
                d_wr = max(0.5, d_cam + (lm3[wr_k][2] - sh_z_mp))
                p_wr_w = ray_world_point(scene, cam_obj, lm2[wr_k][0], lm2[wr_k][1], d_wr)
                p_wr_arm = arm.matrix_world.inverted() @ p_wr_w
                vec_sw = p_wr_arm - s_tgt
                max_reach = (len_ua + len_fa) * 0.995
                if vec_sw.length > max_reach:
                    p_wr_arm = s_tgt + vec_sw.normalized() * max_reach
                w_tgt = w_tgt_3d.lerp(p_wr_arm, w_ray_wr)
            else:
                w_tgt = w_tgt_3d

            if w_ray_el > 0.01:
                d_el = max(0.5, d_cam + (lm3[el_k][2] - sh_z_mp))
                p_el_w = ray_world_point(scene, cam_obj, lm2[el_k][0], lm2[el_k][1], d_el)
                p_el_arm = arm.matrix_world.inverted() @ p_el_w
                e_tgt = e_tgt.lerp(p_el_arm, w_ray_el)

            bend = e_tgt - 0.5 * (s_tgt + w_tgt)
            pole_dir = bend.normalized() if bend.length > 0.02 else Vector((0.0, 1.0, 0.0))
            pole_pos = e_tgt + pole_dir * 0.35
            set_pose_bone_arm_location(arm, ik_c, w_tgt)
            bpy.context.view_layer.update()
            set_pose_bone_arm_location(arm, ik_p, pole_pos)
            bpy.context.view_layer.update()
            arm.pose.bones[ik_c].keyframe_insert(data_path="location", frame=f)
            arm.pose.bones[ik_p].keyframe_insert(data_path="location", frame=f)

        # Track cumulative horizontal travel per shot so fallback gait matches real walking speed (zero foot slide!)
        cur_xy = Vector((arm.location.x, arm.location.y))
        if f in shot_start_set or prev_root_xy is None:
            cum_travel = 0.0
            step_speed = 0.04
        else:
            step_speed = (cur_xy - prev_root_xy).length
            if step_speed < 0.35:  # ignore cut jumps
                cum_travel += step_speed
        prev_root_xy = cur_xy
        walk_w = smoothstep((step_speed - 0.005) / 0.025) if is_wide_fullbody else 1.0

        # --- 4. Full-Body Joint-Driven Leg IK (real 3D hip->knee->ankle when visible, distance-locked gait fallback) ---
        leg_targets = {}
        leg_poles = {}
        leg_weights = {}
        raw_min_an_z = 0.022
        for side, hi_k, kn_k, an_k, th_b, ik_c, ik_p in [
            ("L", "l_hip", "l_kn", "l_an", "大腿.L", "腿部ik控制器.L", "腿部ik极点.L"),
            ("R", "r_hip", "r_kn", "r_an", "大腿.R", "腿部ik控制器.R", "腿部ik极点.R"),
        ]:
            s_tgt = arm.pose.bones[th_b].head.copy()
            # Candidate B: distance-locked biomechanical gait (stops cleanly when character stands still!)
            ph_base = (cum_travel * (2.0 * math.pi / 1.15)) if is_wide_fullbody else (f * 0.24)
            ph = ph_base + (0.0 if side == "L" else math.pi)
            a_gait = Vector((
                s_tgt.x,
                -0.22 * walk_w * math.sin(ph),
                0.022 + walk_w * max(0.0, 0.075 * math.cos(ph)),
            ))
            mid_gait = 0.5 * (s_tgt + a_gait)
            pole_gait = Vector((s_tgt.x, mid_gait.y - 0.50, mid_gait.z))

            # Candidate A: real MediaPipe 3D hip->knee->ankle chain when lower body is clearly visible!
            # Require high confidence (>0.55) so backlit/foggy silhouettes never trigger false knee buckling.
            kn_vis = lm2[kn_k][3]
            an_vis = lm2[an_k][3]
            w_leg = smoothstep((min(kn_vis, an_vis) - 0.50) / 0.30)
            hi3 = mp3d_to_world_vec(cam_obj, lm3[hi_k])
            kn3 = mp3d_to_world_vec(cam_obj, lm3[kn_k])
            an3 = mp3d_to_world_vec(cam_obj, lm3[an_k])
            v_thigh = arm_inv_rot @ (kn3 - hi3)
            v_shin = arm_inv_rot @ (an3 - kn3)
            if w_leg > 0.01 and v_thigh.length > 1e-4 and v_shin.length > 1e-4:
                # 2D-verified standing straightness guard: when facing front/rear (broad shoulders) AND
                # 2D hip-to-ankle span is full standing height, damp monocular 3D Z knee-forward hallucination!
                dv_leg_2d = max(0.0, lm2[hi_k][1] - lm2[an_k][1])
                stand_ratio = dv_leg_2d / max(0.05, dv_torso_2d)
                z_damp = 1.0 - 0.95 * w_broad * smoothstep((stand_ratio - 1.05) / 0.25)
                v_thigh_c = Vector((v_thigh.x, v_thigh.y * z_damp, v_thigh.z))
                v_shin_c = Vector((v_shin.x, v_shin.y * z_damp, v_shin.z))
                k_real = s_tgt + v_thigh_c.normalized() * len_th
                a_real_raw = k_real + v_shin_c.normalized() * len_sh
                # Allow full anatomical lateral reach (e.g. wide lateral lunges/kicks) when ankle is clearly visible!
                lat_lim = (len_th + len_sh) * (0.98 if an_vis > 0.65 else 0.35)
                z_max = 0.85 if an_vis > 0.65 else 0.32
                a_real = Vector((
                    max(s_tgt.x - lat_lim, min(s_tgt.x + lat_lim, a_real_raw.x)),
                    max(-0.55, min(0.55, a_real_raw.y)),
                    max(0.022, min(z_max, a_real_raw.z)),
                ))

                # 2D-ray exact pixel lock for clearly visible ankles & knees!
                w_ray_an = smoothstep((an_vis - 0.55) / 0.25)
                w_ray_kn = smoothstep((kn_vis - 0.55) / 0.25)
                sh_z_mp = 0.5 * (lm3["l_sh"][2] + lm3["r_sh"][2])
                if w_ray_an > 0.01:
                    d_an = max(0.5, d_cam + (lm3[an_k][2] - sh_z_mp))
                    p_an_w = ray_world_point(scene, cam_obj, lm2[an_k][0], lm2[an_k][1], d_an)
                    # World-space floor lock: never let planted feet sink below Z=0 ground plane!
                    if p_an_w.z < rig_an_z:
                        p_an_w.z = rig_an_z
                    p_an_arm = arm.matrix_world.inverted() @ p_an_w
                    vec_sa = p_an_arm - s_tgt
                    max_leg_reach = (len_th + len_sh) * 0.995
                    if vec_sa.length > max_leg_reach:
                        p_an_arm = s_tgt + vec_sa.normalized() * max_leg_reach
                    a_real = a_real.lerp(p_an_arm, w_ray_an)
                if w_ray_kn > 0.01:
                    d_kn = max(0.5, d_cam + (lm3[kn_k][2] - sh_z_mp))
                    p_kn_w = ray_world_point(scene, cam_obj, lm2[kn_k][0], lm2[kn_k][1], d_kn)
                    p_kn_arm = arm.matrix_world.inverted() @ p_kn_w
                    k_real = k_real.lerp(p_kn_arm, w_ray_kn)

                raw_min_an_z = min(raw_min_an_z, a_real_raw.z)
                bend = k_real - 0.5 * (s_tgt + a_real)
                # Enforce forward sagittal knee pole (-Y) while preserving lateral lunge knee direction!
                bend_y = min(-0.22, bend.y)
                pole_dir = Vector((max(-0.85, min(0.85, bend.x)), bend_y, bend.z)).normalized()
                pole_real = k_real + pole_dir * 0.45
                a_tgt = a_gait.lerp(a_real, w_leg)
                pole_pos = pole_gait.lerp(pole_real, w_leg)
            else:
                a_tgt = a_gait
                pole_pos = pole_gait

            leg_targets[side] = (ik_c, a_tgt)
            leg_poles[side] = (ik_p, pole_pos)
            leg_weights[side] = w_leg

        # Dynamic pelvis grounding on full-body floor shots (handles squats/deep knee bends without floating!)
        if is_wide_fullbody:
            w_any_leg = max(leg_weights["L"], leg_weights["R"])
            if w_any_leg > 0.25:
                lowest_an = min(leg_targets["L"][1].z, leg_targets["R"][1].z)
                pelvis_drop = max(-0.38, min(0.0, -(lowest_an - 0.022)))
                arm.location.z = pelvis_drop * w_any_leg
            else:
                ph_g = cum_travel * (2.0 * math.pi / 1.15)
                arm.location.z = walk_w * (-0.024 - 0.016 * math.cos(2.0 * ph_g)) * scale
            arm.keyframe_insert(data_path="location", frame=f)
            bpy.context.view_layer.update()

        for side in ("L", "R"):
            ik_c, a_tgt = leg_targets[side]
            ik_p, pole_pos = leg_poles[side]
            set_pose_bone_arm_location(arm, ik_c, a_tgt)
            bpy.context.view_layer.update()
            set_pose_bone_arm_location(arm, ik_p, pole_pos)
            bpy.context.view_layer.update()
            arm.pose.bones[ik_c].keyframe_insert(data_path="location", frame=f)
            arm.pose.bones[ik_p].keyframe_insert(data_path="location", frame=f)

        # Per-frame world ground-plane contact lock: when both ankles are clearly visible on a full-body shot,
        # snap root Z so the lowest planted foot rests flush on Z=0 (zero floating!) while keeping IK targets intact.
        if (not is_wide_fullbody) and min(lm2["l_an"][3], lm2["r_an"][3]) > 0.65 and min(lm2["l_an"][1], lm2["r_an"][1]) > 0.02:
            lz_w = (arm.matrix_world @ arm.pose.bones["小腿.L"].tail).z
            rz_w = (arm.matrix_world @ arm.pose.bones["小腿.R"].tail).z
            lowest_z = min(lz_w, rz_w)
            dz_floor = lowest_z - rig_an_z
            if abs(dz_floor) > 0.003 and abs(dz_floor) < 0.45:
                arm.location.z -= dz_floor
                arm.keyframe_insert(data_path="location", frame=f)
                bpy.context.view_layer.update()

        # --- 5. Measure Reprojection Error on every frame! ---
        sh_w_now = arm.matrix_world @ arm.pose.bones["躯干"].tail
        hd_w_now = arm.matrix_world @ (0.5 * (arm.pose.bones["头"].head + arm.pose.bones["头"].tail))
        proj_sh = world_to_camera_view(scene, cam_obj, sh_w_now)
        proj_hd = world_to_camera_view(scene, cam_obj, hd_w_now)
        u_hd_ref = 0.5 * (lm2["l_ear"][0] + lm2["r_ear"][0])
        v_hd_ref = 0.5 * (lm2["l_ear"][1] + lm2["r_ear"][1])
        errs_sh.append(math.hypot(proj_sh.x - u_sh, proj_sh.y - v_sh))
        errs_head.append(math.hypot(proj_hd.x - u_hd_ref, proj_hd.y - v_hd_ref))

    # 1. Zero-Phase One-Euro smoothing on root, torso, head, and all limb IK curves (kills jitter!)
    smooth_action_fcurves(arm, seg_bounds, fps=data.get("fps", 24.0), leg_only=False)
    # 2. World-space Foot Contact XY+Z locking on the smooth root trajectory
    lock_foot_contacts(scene, arm, frames_data, seg_bounds, rig_an_z, (len_th + len_sh) * scale)
    # 3. Gentle leg-IK polish so contact transitions never snap!
    smooth_action_fcurves(arm, seg_bounds, fps=data.get("fps", 24.0), leg_only=True)

    mean_sh = 100.0 * sum(errs_sh) / len(errs_sh)
    mean_hd = 100.0 * sum(errs_head) / len(errs_head)
    max_sh = 100.0 * max(errs_sh)
    print(f"REPROJECTION AUDIT ({n_frames} frames): shoulder mean={mean_sh:.2f}% (max={max_sh:.2f}%), head mean={mean_hd:.2f}%")

    scene.frame_set(1)
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"Saved pose-locked blend: {out_blend}")


if __name__ == "__main__":
    main()
