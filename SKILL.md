---
name: blender-video-matchmove-ik
description: >-
  Video-to-white-model (视频转白模 / 3D previs) workflow in Blender: converts live-action or
  reference video scenes into clean 3D blockout/white-model scenes where every human character is
  instantiated from the user's standard IK/FK rig asset (`简单角色ikfk_骨骼绑定.blend`), aligned
  1:1 to the reference video via full-frame overlay matchmove with Frankfurt eye-ear gaze pitch,
  decoupled arm swing, anti-twitch filtering, wide-shot exit depth, zero-drift IK gait, and
  multi-frame verification. Use whenever the user asks to turn a video into a 3D white-model/previs
  in Blender, replace characters with the standard IK/FK rig, overlay a synced reference video in
  camera view, or fix foot sliding, gaze pitch, arm swing, twitching, and standing marks.
---

# Video-to-White-Model (视频转白模) — Standard IK/FK Rig Workflow

Convert any reference video (or rough previs `.blend`) into a clean Blender 3D white-model / previs scene where **all human characters MUST use the bundled standard IK/FK rig asset**.

## Quick-Start Pipeline (一键标准流程)

For any new reference video `<video.mp4>`, execute in order:

1. **Mandatory Pre-Flight Analysis (Step 1)**: Watch key frames of `<video.mp4>` and explicitly note:
   - Protagonist acting, posture, physical state, and atmosphere (e.g., staggering/hunched vs. upright confident walk, athletic action, static dialogue).
   - Gaze & expression direction (`抬头看` / `平视` / `低头`).
   - Exact shot list and **all visible/partially occluded characters** (never delete background/occluded characters).
2. **Environment check (first run only)**:
   ```bash
   bash scripts/setup_env.sh
   ```
3. **Extract exact shot cuts + 2D/3D pose** (pass `--num-poses N` for multi-person shots):
   ```bash
   .venv/bin/python scripts/extract_pose.py <video.mp4> <pose.json> [--num-poses 1]
   ```
4. **Auto-calibrate per-shot camera focal length, pitch, roll & gravity/ground plane (GeoCalib)**:
   ```bash
   .venv/bin/python scripts/calibrate_camera_ground.py <video.mp4> <pose.json>
   ```
5. **Bootstrap scene & LOCK GROUND PLANE / PERSPECTIVE REFERENCE LINES FIRST (Step 2 — Mandatory before animating characters!)**:
   ```bash
   Blender --background --python scripts/init_white_model_scene.py -- <video.mp4> <pose.json> <female|male> <scene.blend>
   ```
   `init_white_model_scene.py` automatically applies the GeoCalib `lens_mm`, `pitch_deg`, and `roll_deg` to each shot camera and creates `场景参考_地面与参考线` (`白模_地面_Z0` + 1m perspective reference grid). Verify floor-wall seams and block out key walls/pillars/doorways/furniture before solving character pose.
6. **Solve 1:1 screen-space matchmove + full-body IK + Foot-Contact XY Lock** (pass `--person K` per character on multi-person shots):
   ```bash
   Blender --background <scene.blend> --python scripts/apply_matchmove_ik.py -- <pose.json> <armature_name> <out.blend> [--person 0]
   ```
7. **Multi-frame 50/50 overlay + 3D ground-contact verification (Step 5)**: Render key beats across every shot with `CYCLES` on `CPU` and visually inspect before delivering.

---

## Bundled Assets & Scripts

- `./assets/简单角色ikfk_骨骼绑定.blend` — Standard IK/FK character rig (`骨架.001` 20 bones, rest height `1.767m`, faces local `-Y`, `.L` is `+X`, `.R` is `-X`; mesh `立方体.001` with slot 0 body + slot 1 dark visor `材质.003`).
- `./assets/pose_landmarker_full.task` — Offline MediaPipe `PoseLandmarker` model.
- `./scripts/setup_env.sh` — Sets up isolated `.venv` (`opencv-python-headless`, `mediapipe`, `numpy`, `scipy`, `geocalib`).
- `./scripts/run_pipeline.sh` — One-click runner chaining `extract_pose.py` → `calibrate_camera_ground.py` → `init_white_model_scene.py` → `apply_matchmove_ik.py`.
- `./scripts/extract_pose.py` — Auto-detects exact shot cuts, extracts per-frame 2D `(u, v_blender)` + 3D world pose landmarks (supports `--num-poses N` multi-person tracking with stable left-to-right IDs), and outputs a per-shot **joint-state diagnostic summary**.
- `./scripts/calibrate_camera_ground.py` — Runs ETH Zurich **GeoCalib** (pinhole model, cached offline in `./assets/torch_cache/`) to auto-calibrate per-shot `lens_mm`, `pitch_deg`, and `roll_deg` (gravity / ground plane orientation) directly into `pose.json`.
- `./scripts/init_white_model_scene.py` — Bootstraps a clean Blender scene applying GeoCalib camera calibration, `场景参考_地面与参考线` (`白模_地面_Z0` + 1m perspective reference grid), full-frame synced overlay, and cleaned standard IK/FK rig.
- `./scripts/apply_matchmove_ik.py` — Drives the rig (`--person K` for multi-person shots) with **Floor-Ray Depth Solve** (immune to torso-lean foreshortening), automatic ground-plane locking (`Z = 0`), **Zero-Phase One-Euro adaptive anti-jitter filtering**, **2D-pixel-velocity + Z=0 Foot-Contact Locking**, 2D-ray exact pixel locking on all 4 limbs, Frankfurt eye-ear gaze pitch, decoupled arm visibility + anti-phase occluded swing, and automated `world_to_camera_view` reprojection audit.

---

## Step 1: Mandatory First Action — Scene, Acting, Gaze & Physical State Analysis

**Never apply one rigid motion preset to every video.** Before running pose solving or animation, analyze:

1. **Physical State & Atmosphere**:
   - *Staggering / off-balance fearful walk (`走路趔趄、重心不稳` + `微微佝偻前倾` + `抬头张望`)* → preserve low-frequency torso sway/stoop and upward gaze; apply occluded-limb damping and slew-rate clamping so stumbles or side-profile occlusions never twitch.
   - *Confident / upright walk* → keep spine upright (`0°`), steady stride cadence, strict zero-drift foot locks.
   - *Fast action / athletic* → relax slew-rate limits and use tighter smoothing windows.
   - *Static dialogue / subtle acting* → tighten root/foot locks and prioritize head/hand fidelity.
2. **Gaze & Head Pitch (`视线/表情/仰俯角`)**:
   - Explicitly verify whether the subject is looking **up (`抬头看`)**, **level (`平视`)**, or **down (`低头`)**.
   - **NEVER** compute head forward from `ear_mid -> nose` (the nose tip sits `~18°` below the ear-eye horizontal plane and falsely turns upward gaze into looking down). Always use the anatomical **Frankfurt gaze plane (`ear_mid -> eye_mid`)** and visibility-weighted eye-line (`l_eye - r_eye`) so the rig's dark visor aligns with the actor's eyes and gaze.
3. **Complete Character Inventory & Shot Timing**:
   - Audit exact `size`, `frame_duration`, `fps`, and auto-detected shot cut frames (never guess cuts). Match `scene.sync_mode = 'FRAME_DROP'`.
   - Include **every** visible or partially occluded character (e.g., a head peeking behind a car). Never delete background characters.
   - Match exact frame-exit timings (leave clean empty shots when the actor exits frame).

---

## Step 2: Mandatory Standard Rig Setup & Gender Color Convention

- **Objects to Append** (per character): `骨架.001`, `立方体.001`, and shared custom bone shapes (`根骨外观`, `头外光`, `躯干外观`, `手掌外观`, `自定义菜单外光`, `极向目标外观`) into a hidden helper collection. **Do NOT append** `预览相机`.
- **Post-Append Cleanup**:
  1. Clear leftover action (`arm.animation_data.action = None`) **without** deleting drivers; retarget all driver targets to `arm`; reset all pose bones to identity.
  2. **Explicitly unmute and activate all 4 IK constraints** (`小腿.L`, `小腿.R`, `小臂.L`, `小臂.R`): the source asset ships with all 4 IK constraints `mute = True` and `influence = 0.0` (with no drivers). Always set `c.mute = False`, `c.influence = 1.0`, `c.target = arm`.
  3. **Gender / Role Colors** (unless user specifies otherwise): Male = Blue `(0.06, 0.36, 1.0, 1.0)`, Female = Red `(1.0, 0.07, 0.10, 1.0)` on slot 0, preserving dark visor slot 1 (`材质.003`).

---

## Step 3: Scene Reference, Ground Plane & Perspective Reference Lines FIRST (先定场景参考线与地平面)

**Mandatory Order Rule**: Always establish the **ground plane (`Z = 0`) and perspective reference lines** BEFORE placing or animating characters — never animate a character first and chase the floor afterward.

1. Copy the reference MP4 next to the output `.blend` file so paths stay valid.
2. Enable 3D viewport overlays (`space.overlay.show_overlays = True`, `view_perspective = 'CAMERA'`) — hidden overlays hide Camera Background Images completely.
3. Configure each shot camera's Background Image (`IMAGE` / `MOVIE`, `display_depth = 'FRONT'`, `alpha = 0.45`) and parent a toggleable full-frame semi-transparent overlay plane (`参考视频_全屏叠图对照`).
4. **Extract Perspective Reference Lines & Lock `Z = 0` Ground Plane**:
   - Identify at least **2 horizontal floor-wall seams / floor planks** and **2 vertical architectural lines** (pillars, doorframes, window mullions) in each shot to locate the **horizon line (地平线)** and **vanishing point (灭点)**.
   - Adjust each shot camera's `lens`, height `Z`, `pitch`, and `roll` until `白模_地面_Z0` and `场景参考线_地面透视网格` align 1:1 with the real floor and wall seams in the 50/50 overlay.
   - Add simplified white-model architectural anchors (back wall seam, doorways, pillars, key props) on `Z = 0` as spatial scale references.
5. **Only after the ground plane & camera are verified**, run `apply_matchmove_ik.py` so the character's planted feet lock flush onto `Z = 0` (`0.000m` float) with `< 2%` screen-space overlap via `world_to_camera_view`.

---

## Step 4: Full-Body Joint Matchmove, Ground-Plane Lock & Anti-Twitch Rules

- **Ground-Plane Lock (`Z = 0`, Zero Floating)**:
  - On full-body shots with visible ankles (`an_vis > 0.65`), calibrate static camera height `Z` from planted ankle rays and enforce a per-frame lowest-foot world-Z floor lock (`Z = 0.022m`) so feet rest flush on `Z = 0` across standing, walking, lunging, and squatting (`< 1.5cm` variance, zero floating or underground clipping).
  - Calibrate a single shot-level standing `head-to-ankle / head-to-hip` ratio (`k_ratio`) so crouching/lunging never causes a sudden depth jump.
- **2D-Ray Pixel Lock on All 4 Limbs (True 1:1 Full-Body Replication)**:
  - Project clearly visible wrists, elbows, knees, and ankles (`vis > 0.55`) onto their exact 2D camera rays at `d_cam + dz_mp3d`, clamped only to exact anatomical limb reach (`0.995 * (len1 + len2)`).
  - Allow full anatomical lateral leg reach (`±0.98 * (len_th + len_sh)`) and high lift (`0.85m`) when ankles are clearly visible so wide lateral lunges, squats, and kicks replicate 1:1.
  - Keep IK controller slew limits fast enough (`0.14 m/frame`, `radius = 1`) for rapid athletic arm raises/kicks so limbs never lag behind the actor.
- **Decoupled Upper-Arm & Forearm Visibility + Anti-Phase Occluded Swing**:
  - Weight upper-arm (`sh -> el`) by `el_vis` and forearm (`el -> wr`) by `wr_vis` so wrists dipping below frame never freeze the upper arm.
  - When a far arm is occluded behind the torso in side profile, couple its fallback fore-aft swing in anti-phase (`-0.85 × visible opposite arm swing`) instead of freezing it.
- **2D-Guarded Yaw, Lumbar Twist & Anti-Twitch Filtering**:
  - Guard broad-shouldered front/rear views via 2D shoulder-width ratio, clamp lumbar spine twist `te.z` to `±22°`, and damp false knee-forward bends when 2D leg height shows upright standing.
  - Apply bidirectional (zero-phase) slew-rate clamping + triangular smoothing per shot segment (with `±10°` head roll clamp) to kill occlusion twitches while preserving real staggers.
- **Wide-Shot Receding Depth & Zero-Drift Fallback Gait**:
  - In wide full-body shots (`v_hd - v_hip < 0.24`), solve depth from head-to-ankle (`v_hd - v_an`), infer front/rear facing from 2D shoulder order (`l_sh.u < r_sh.u` = rear), and extrapolate smooth receding walk depth **only** when detection genuinely flatlines (`>= 10` frames) at the tail of an exit shot.
  - Drive fallback leg gait from cumulative root travel distance (`cum_travel`) so feet stop cleanly when standing still (`0.000 m/frame` slip).

---

## Step 5: Multi-Frame Verification & Delivery Quality Gates

Before delivering any `.blend` file, verify all of the following (always render headless checks with `CYCLES` on `CPU` — EEVEE crashes on Metal in headless sandbox):

1. **Reprojection Audit**: Confirm `world_to_camera_view` mean shoulder error `< 2–3%` and per-limb wrist/ankle alignment across key beats.
2. **Deform-Bone Motion Assertion**: Confirm `小腿.L/R.tail` and `小臂.L/R.tail` displace `> 0.15m` during active motion (catches muted IK immediately).
3. **Ground-Plane Contact Check (3D Perspective Render)**: Confirm lowest planted ankle world Z stays near `+0.022m` (zero floating) and visually verify floor contact shadows from an angled 3D perspective camera.
4. **Visual 50/50 Overlay Inspection**: Inspect rendered camera overlays across **every** shot (start, mid-action, peak bend/raise, stagger/turn, exit, wide/ending shot) checking:
   - Aligned `Z = 0` ground plane & architectural reference lines
   - 1:1 head/shoulder/torso/arm/leg/shoe overlap & scale
   - Correct gaze direction (`抬头` / `平视` / `低头`) with dark visor aligned to actor's eyes
   - Both left and right arms swinging naturally (no frozen arm, no lag, no twitch)
   - Smooth depth progression in wide shots (no marching in place) & clean frame exits
4. **Safe Save**: Write to a new `.blend` file (never overwrite user source files) and remind the user to run **File → Revert** if Blender already has the file open.
