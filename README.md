# CellCultureLab · 细胞培养机器人仿真（Isaac Sim 6.1）

UR5e + 官方 Robotiq 2F-85 的细胞培养耗材操作仿真：场景资产、v01.5 任务套件、
隔离录制管线、真物理抓取教师、资产展示成片链。

## 环境

- Isaac Sim 6.1（headless 可用；GPU 默认，`--gpu-cap` 见 runner 参数）
- Python：使用 Isaac Sim 配套 venv（本机 `C:/Users/73/IsaacLab/.venv/Scripts/python.exe`）
- 环境变量：`PYTHONIOENCODING=utf-8`
- 场景打开一律用**绝对路径**（相对路径会静默打开空舞台）

## 目录结构

```
assets/            场景资产（耗材、夹具、工位）+ 官方 Robotiq 2F-85 挂装场景
  scenes/gripper_official_v01.usda   官方夹爪强子层壳（AssemblerFixedJoint 焊到 wrist_3）
  robotiq_opensource/                Robotiq 官方开源 URDF/CAD/网格（ros-industrial-attic/robotiq）
vendor/            外部依赖克隆（不入库，见"外部依赖"）
scripts/           评测/录制入口与工具（eval_task_goal.py、_robot_ik.py 等）
outputs/
  scenes/          逐资产场景壳 asset_*_go.usda（子层 = 官方夹爪壳 + 整包 biolab_main_v09）
  task_suite/      任务套件 tasks_v01.5*.json、逐题判读 JSON、合并档
  rec_outage_patch.py    录制教师补丁（视图空窗跳帧、stop 位姿回写、真抓取/推挡教师）
  run_record_isolated.py 逐题隔离录制（v01.5 套件）
  rec_asset_showcase.py  7 资产展示特写重录（跟拍机位）
  make_grasp_scene.py    场景烘焙（官方 CAD 指片/挂装、PadBox、挡墙）
  make_asset_videos.py   成片合成（逐条 mp4 + 合集 + index.html）
  collect_grasp_info.py  从教师日志提取逐件抓取方式与实测证据 → grasp_info_assets.json
  asset_showcase/        成片交付目录（本地生成，不入库；index.html 可双击打开）
  demo_arm_v015/、demo_assets_closeup_hd/、report_v01.5/
                    录制数据与成片（本地，不入库）
docs/              历史诊断文档（中文）
tasks/             任务描述
```

## 核心链路

1. **场景壳**：`outputs/scenes/asset_<name>_go.usda` = 强子层 `assets/scenes/gripper_official_v01.usda`
   （停旧夹爪、焊官方 2F-85）+ 整包 `biolab_main_v09`，仅保留目标件与必要夹具。
2. **任务套件**：`outputs/task_suite/tasks_v01.5_assets_seed0.json`（逐题带 `scene` 绝对路径）。
3. **录制**（每题一个 Isaac 进程，超时杀 + 汇总）：
   - 通用 v01.5：`outputs/run_record_isolated.py --suite v01.5 --seed 0`
   - 资产展示：`outputs/rec_asset_showcase.py --ids asset_tube1p5,...`
   - 物理教师开关：`REC_ARM_GRASP=1`（真抓取/推挡，官方夹爪 `_go` 场景）；
     `REC_ARM_CONV=1` 为运动学回退（仅历史兼容）。
4. **判读**：`well-formed` = 终点物体 PhysX 位姿落任务容差（台面放置 dxy≤30 mm、|Δz|≤5 mm；
   50 mL 入槽 12/24 mm；枪头 35/20 mm）且录制样本卫生（不弹飞、位姿列全程可读）。
5. **成片**：`outputs/make_asset_videos.py` → `outputs/asset_showcase/`（7 条单件 mp4 +
   `all_assets.mp4` 合集 + `index.html`，1920×838，逐件盖实测徽章）。

## 数据格式（hdf5）

`data/obs/image`、`data/obs/image_wrist1`（逐帧 RGB）、`data/actions_joint`、
`data/obs/agent_pos`（末端位姿）、`data/obs/object_pose`；attrs：
`success_verdict`（well-formed / BROKEN / no-sample）、`language_instruction`。

## 外部依赖

- `vendor/isaacsim_assets`：`https://github.com/robotiq/isaacsim_assets`（验证于 commit 15c3d8f），
  场景引用其中 `grippers/Robotiq_2F_85/`。克隆到 `vendor/isaacsim_assets` 即可：
  `git clone https://github.com/robotiq/isaacsim_assets.git vendor/isaacsim_assets`
- 官方开源指部 CAD 已入库：`assets/robotiq_opensource/`（ros-industrial-attic/robotiq, kinetic-devel）。

## 当前状态（2026-12-04）

资产单件展示 7/7 well-formed：4 件真摩擦抓取（fj 受阻签名 + 提升 ≥45 mm + 滑移 ≤0.9 mm）、
3 件宽件推挡（终点差 1.4–17.0 mm）。成片与索引见 `outputs/asset_showcase/`。
真抓取关键配方：`close_gap` 表面即停（垫隙对物径），straddle 双轴射线定心（TCEN）；
详见 `outputs/rec_outage_patch.py` 内注释与 `docs/`。
