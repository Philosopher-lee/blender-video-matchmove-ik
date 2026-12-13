# blender-video-matchmove-ik — 视频转 Blender 白模 Skill 组合包

> **Video-to-3D White-Model (Previs) Pipeline & Agent Skill for Blender**
> Automatically convert live-action reference videos into clean 3D Blender blockout/previs scenes using a standard IK/FK character rig, GeoCalib camera & ground-plane calibration, MediaPipe 2D/3D pose extraction, Floor-Ray depth solving, 2D limb ray-locking, zero-phase One-Euro filtering, and foot-contact locking.

将任意参考视频自动转换为 **Blender 3D 白模 / Previs 工程**，强制使用标准 IK/FK 角色资产（`简单角色ikfk_骨骼绑定.blend`，男蓝 / 女红），内置离线模型与全流程自动化脚本。

## 组合包内含文件

```text
blender-video-matchmove-ik/
├── SKILL.md                                  # Agent 技能规范与全部防坑质量红线
├── README.md                                 # 使用与部署说明
├── assets/
│   ├── 简单角色ikfk_骨骼绑定.blend            # 标准 IK/FK 白模角色资产
│   ├── pose_landmarker_full.task             # MediaPipe PoseLandmarker 离线模型
│   └── torch_cache/geocalib/pinhole.tar      # ETH Zurich GeoCalib 离线相机/地平面标定模型
└── scripts/
    ├── setup_env.sh                          # 一键创建隔离 .venv 虚拟环境
    ├── run_pipeline.sh                       # 一键串联全流程脚本
    ├── extract_pose.py                       # 自动切镜 + 2D/3D 姿态提取（支持多人 --num-poses）+ 关节摘要
    ├── calibrate_camera_ground.py            # GeoCalib 自动反求焦距、俯仰、横滚与重力地平面
    ├── init_white_model_scene.py             # 自动建场（地平面+透视网格+全屏叠图+开启全部 IK 约束）
    └── apply_matchmove_ik.py                 # 1:1 射线锁位 + 法兰克福视线 + 零相位 One-Euro 滤波 + 脚底接触锁
```

## 快速安装与使用

### 1. 作为 Agent Skill 安装
将解压后的 `blender-video-matchmove-ik/` 文件夹放入 `~/.agents/skills/`（或项目 `.agents/skills/`），然后执行一次环境初始化：
```bash
bash ~/.agents/skills/blender-video-matchmove-ik/scripts/setup_env.sh
```
之后在对话中直接附带参考视频并说：**“按白模 skill 转成 Blender 白模”** 即可自动调用。

### 2. 命令行一键运行
```bash
bash scripts/run_pipeline.sh <参考视频.mp4> <female|male> <输出工程.blend> [人数，默认1]
```
> 若 Blender 安装路径不在默认 `/Applications/Blender.app/Contents/MacOS/Blender`，可在命令前加 `BLENDER_BIN=/path/to/blender`。

## 核心能力特性
- **先定地平面与参考线**：内置 GeoCalib 自动标定焦距、俯仰与重力地平面，建场自动生成 `Z=0` 地面与 1m 透视网格。
- **地平面射线直接求深（Floor-Ray Depth Solve）**：不受弯腰、前倾、深蹲带来的躯干透视缩短影响，避免纵深跳变。
- **四肢 2D 相机射线像素锁位**：高可见度手腕、手肘、膝盖、脚踝直接贴合 2D 画面射线，完整还原大跨步、高举臂、格挡出拳等大幅动作。
- **法兰克福耳眼视线平面**：准确识别抬头看 / 平视 / 低头，护目镜条对准真人双眼。
- **零相位 One-Euro 自适应滤波 + 2D 零速脚底接触锁**：慢速定势零抖动、快速出拳零滞后，支撑脚世界 XY 零滑步。
- **多人追踪与角色分派**：支持 `--num-poses N` 与 `--person K` 分别驱动蓝男 / 红女标准骨架。
