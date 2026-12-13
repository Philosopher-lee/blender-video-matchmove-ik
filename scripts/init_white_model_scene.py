#!/usr/bin/env python3
"""
Bootstrap a clean Blender white-model scene from any reference video + pose.json:
- Matches exact video resolution, FPS, frame range, and FRAME_DROP sync
- Creates per-shot cameras bound to exact detected shot_starts timeline markers
- Mounts full-frame synced reference video (Camera Background Image FRONT + toggleable overlay plane)
- Appends the bundled standard IK/FK rig (简单角色ikfk_骨骼绑定.blend), cleans leftover actions,
  retargets drivers, unmutes all 4 IK constraints, and applies Male Blue / Female Red material

Usage:
  Blender --background --python scripts/init_white_model_scene.py -- <video.mp4> <pose.json> <female|male> <out.blend>
"""
import bpy
import os
import sys
import json
import shutil
import math


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_character_material(name, rgba):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.55
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = 0.18
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_overlay_material(img):
    mat = bpy.data.materials.new(name="材质_参考视频全屏叠图")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.48
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emis = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.image_user.use_auto_refresh = True
    tex.image_user.frame_duration = img.frame_duration
    tex.image_user.frame_start = 1
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def append_standard_rig(skill_dir, gender, scene):
    rig_blend = os.path.join(skill_dir, "assets", "简单角色ikfk_骨骼绑定.blend")
    if not os.path.exists(rig_blend):
        raise FileNotFoundError(f"Missing standard rig asset: {rig_blend}")

    shapes_col = bpy.data.collections.new("骨骼外观_辅助")
    scene.collection.children.link(shapes_col)
    shapes_col.hide_viewport = True
    shapes_col.hide_render = True

    shape_names = ["根骨外观", "头外光", "躯干外观", "手掌外观", "自定义菜单外光", "极向目标外观"]
    with bpy.data.libraries.load(rig_blend, link=False) as (data_from, data_to):
        to_load = [n for n in ["骨架.001", "立方体.001"] + shape_names if n in data_from.objects]
        data_to.objects = to_load

    arm = None
    mesh = None
    for obj in data_to.objects:
        if obj is None:
            continue
        if obj.name in shape_names:
            shapes_col.objects.link(obj)
        else:
            scene.collection.objects.link(obj)
            if obj.type == "ARMATURE":
                arm = obj
            elif obj.type == "MESH":
                mesh = obj

    if arm is None or mesh is None:
        raise RuntimeError("Failed to append 骨架.001 and 立方体.001 from standard rig asset")

    prefix = "女_红" if gender == "female" else "男_蓝"
    arm.name = f"{prefix}_骨架"
    mesh.name = f"{prefix}_白模"

    # Clear leftover action WITHOUT removing drivers
    if arm.animation_data:
        arm.animation_data.action = None
        for drv in arm.animation_data.drivers:
            for var in drv.driver.variables:
                for tgt in var.targets:
                    if tgt.id_type == "OBJECT":
                        tgt.id = arm

    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)

    # Explicitly unmute and activate all 4 IK constraints
    for bn in ["小腿.L", "小腿.R", "小臂.L", "小臂.R"]:
        pb = arm.pose.bones.get(bn)
        if pb:
            for c in pb.constraints:
                if c.type == "IK":
                    c.mute = False
                    c.influence = 1.0
                    c.target = arm

    # Assign Male Blue or Female Red material to slot 0, preserving dark visor slot 1
    rgba = (1.0, 0.07, 0.10, 1.0) if gender == "female" else (0.06, 0.36, 1.0, 1.0)
    mat_name = "材质_女性红色" if gender == "female" else "材质_男性蓝色"
    body_mat = make_character_material(mat_name, rgba)
    if len(mesh.data.materials) > 0:
        mesh.data.materials[0] = body_mat
    else:
        mesh.data.materials.append(body_mat)

    return arm, mesh


def main():
    argv = sys.argv
    if "--" not in argv:
        raise RuntimeError("Usage: init_white_model_scene.py -- <video.mp4> <pose.json> <female|male> <out.blend>")
    args = argv[argv.index("--") + 1:]
    video_path, pose_json, gender, out_blend = args[0], args[1], args[2].lower(), args[3]
    skill_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    with open(pose_json, "r", encoding="utf-8") as f:
        pdata = json.load(f)

    clear_scene()
    scene = bpy.context.scene
    res_x = int(pdata["width"])
    res_y = int(pdata["height"])
    fps = int(round(pdata["fps"])) or 24
    n_frames = int(pdata["frame_count"])
    shot_starts = pdata["shot_starts"] or [1]

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = n_frames
    scene.sync_mode = "FRAME_DROP"
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"

    # Copy reference video alongside output .blend for portability
    out_dir = os.path.dirname(os.path.abspath(out_blend))
    os.makedirs(out_dir, exist_ok=True)
    local_vid = os.path.join(out_dir, os.path.basename(video_path))
    if os.path.abspath(video_path) != os.path.abspath(local_vid):
        shutil.copy2(video_path, local_vid)
    img = bpy.data.images.load(local_vid)
    img.source = "MOVIE"

    # Ground plane + 1m reference grid / wall-seam guide + neutral studio light
    ref_col = bpy.data.collections.new("场景参考_地面与参考线")
    scene.collection.children.link(ref_col)

    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "白模_地面_Z0"
    for c in list(ground.users_collection):
        c.objects.unlink(ground)
    ref_col.objects.link(ground)
    g_mat = make_character_material("材质_白模地面", (0.78, 0.78, 0.78, 1.0))
    ground.data.materials.append(g_mat)

    # Create a 1m-spaced perspective reference grid on Z=0.002 to align camera pitch/lens/height to real floor lines
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=20.0, location=(0.0, 8.0, 0.002))
    grid = bpy.context.active_object
    grid.name = "场景参考线_地面透视网格"
    for c in list(grid.users_collection):
        c.objects.unlink(grid)
    ref_col.objects.link(grid)
    grid.display_type = "WIRE"
    grid.hide_render = True

    bpy.ops.object.light_add(type="AREA", location=(0.0, 3.0, 4.5))
    key_light = bpy.context.active_object
    key_light.name = "白模_主光"
    key_light.data.energy = 600.0
    key_light.data.size = 5.0

    # Overlay collection + per-shot cameras
    ov_col = bpy.data.collections.new("参考视频_全屏叠图对照")
    scene.collection.children.link(ov_col)
    ov_mat = make_overlay_material(img)
    aspect = res_y / float(res_x)

    calibs = {c["shot"]: c for c in pdata.get("camera_calibration", [])}
    cams = []
    for idx, sf in enumerate(shot_starts, start=1):
        cal = calibs.get(idx, {})
        lens_mm = float(cal.get("lens_mm", 35.0))
        pitch_deg = float(cal.get("pitch_deg", 0.0))
        roll_deg = float(cal.get("roll_deg", 0.0))

        cam_data = bpy.data.cameras.new(f"Cam_Shot{idx}")
        cam_data.lens = lens_mm
        cam_data.sensor_width = 36.0
        cam_data.show_background_images = True
        bg = cam_data.background_images.new()
        bg.source = "IMAGE"
        bg.image = img
        bg.image_user.use_auto_refresh = True
        bg.image_user.frame_duration = n_frames
        bg.image_user.frame_start = 1
        bg.frame_method = "FIT"
        bg.display_depth = "FRONT"
        bg.alpha = 0.45

        cam_obj = bpy.data.objects.new(f"Cam_Shot{idx}", cam_data)
        cam_obj.location = (0.0, 3.5, 1.35)
        # In Blender, X=90deg is horizontal; GeoCalib pitch_deg < 0 means camera tilted down toward floor
        cam_obj.rotation_euler = (math.radians(90.0 + pitch_deg), math.radians(roll_deg), 0.0)
        scene.collection.objects.link(cam_obj)
        cams.append(cam_obj)

        marker = scene.timeline_markers.new(f"Shot{idx}", frame=sf)
        marker.camera = cam_obj

        # Full-frame toggleable overlay plane parented to camera at z=-0.5
        d = 0.5
        w = 2.0 * d * (cam_data.sensor_width / (2.0 * cam_data.lens))
        h = w * aspect
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        plane = bpy.context.active_object
        plane.name = f"参考叠图_Shot{idx}"
        for c in list(plane.users_collection):
            c.objects.unlink(plane)
        ov_col.objects.link(plane)
        plane.parent = cam_obj
        plane.location = (0.0, 0.0, -d)
        plane.scale = (w, h, 1.0)
        plane.data.materials.append(ov_mat)
        for attr in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
            if hasattr(plane, attr):
                setattr(plane, attr, False)

    scene.camera = cams[0]
    arm, _ = append_standard_rig(skill_dir, gender, scene)

    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"Initialized white-model scene: {out_blend} | shots={shot_starts} | rig={arm.name}")


if __name__ == "__main__":
    main()
