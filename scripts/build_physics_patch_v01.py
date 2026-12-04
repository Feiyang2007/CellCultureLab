# -*- coding: utf-8 -*-
"""物理开关补丁层：让管类刚体进仿真、让 5430 转子有碰撞。

背景（docs/题面规格缺陷定位_20261201.md）：
  - 1.5 mL 管（RackPool 60 支）与 50 mL 管（RackPoolLarge 20 支）的
    physics:rigidBodyEnabled=False 同时写在 v03 场景层与源资产里；
    碰撞体 physics:collisionEnabled 也是关的；50 mL 的 mass=0、CoM 为 inf 兜底。
  - 5430 转子子树唯一碰撞体 /Rotor/Visual/rotor_visual_0 被显式关掉。

修法遵循 compose_v09 的层哲学：**不改 v03/v08、不改源资产**，
新写一个补丁层 assets/scenes/biolab_physics_patch_v01.usda，
再把 v09 的 subLayers 首位强挂它（sublayers[0] = 最强子层）。
所有 override 按"实际刚体/碰撞体路径"逐条落，可 diff。

12-02 追加（docs 缺陷 12 附，idle 自爆定位）：
  - 50 mL 盖一律压回静态纯视觉（rigidBodyEnabled=False）+ 盖侧碰撞壳全关。
    根因：Tube_A01 的盖是源资产里唯一动态盖，其 ThreadCollision_Female 与管体
    ThreadCollision_Male 互锁，补丁把管体打开后两团动态螺纹出生互穿 → 解算喷射
    （capoff 实验：关盖后 big 族 30 帧零位移）。
  - 小管架 CentrifugeTubeRack 碰撞全关（视觉保留）。根因：格子内侧 12×12 mm
    vs 管径 10.5 mm，每侧净空 0.75 mm；场景首帧全体自由落体 ~1.4 mm，落地微倾
    即楔进格壁，60 支链式互锁 → small 族 f6–f10 延迟自爆。管子改由桌面承托
    （管底 z=0.8719 vs 桌碰撞顶 0.8717，本来贴桌）。

用法：
    D:/IsaacSim5/env/Scripts/python.exe scripts/build_physics_patch_v01.py           # 只打印
    D:/IsaacSim5/env/Scripts/python.exe scripts/build_physics_patch_v01.py --write   # 落盘
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _pxr_env  # noqa: E402

_pxr_env.bootstrap()
from pxr import Gf, Sdf, Usd, UsdPhysics, Vt  # noqa: E402

PROJ = os.path.dirname(HERE)
SCENE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")
PATCH = os.path.join(PROJ, "assets", "scenes", "biolab_physics_patch_v01.usda")

RX_SMALL = re.compile(r"^/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R\d{2}_C\d{2}$")
RX_SMALL_CAP = re.compile(
    r"^/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R\d{2}_C\d{2}/Collision/Cap/"
    r"(OuterRim|MainCylinder)$")
RX_50 = re.compile(r"^/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_[A-Z]\d{2}/TubeWithCap/Tube/Tube$")
RX_50_CAP = re.compile(r"^/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_[A-Z]\d{2}/TubeWithCap/Cap/Cap$")
ROTOR_ROOT = "/World/TaskArea/Equipment/Centrifuge/Rotor"
# 小管架（60 格）碰撞关闭：格子内侧 12.0×12.0 mm vs 管径 10.5 mm，每侧净空仅
# 0.75 mm；场景首帧全体自由落体 ~1.4 mm，落地后微倾即楔进格壁，60 支经同一架子
# 链式互锁 → small 族 f6–f10 延迟自爆（docs 缺陷 12 附）。架子视觉保留、管改由
# 桌面承托（管底 0.8719 vs 桌面 0.8717，本来就是贴桌站姿）。
RACK_OFF_ROOTS = ["/World/TaskArea/Fixtures/CentrifugeTubeRack"]

MASS_50ML = 0.0125          # 空 50 mL 管连盖约 12–14 g，取 12.5 g
COM_50ML = (0.0, 0.0, 0.0574)   # 视觉 z 区间 [0, 0.1147] 的几何中心
COM_SMALL = (0.0, 0.0, 0.0223)  # 视觉 z 区间 [0, 0.0446] 的几何中心

# 驱动增益（force 模式的驱动 = 弹簧，目标位不是硬约束；负载下停在
# k 的平衡静差处，永远差一截 —— 2026-12-01 缺陷 4）：
#   - 安全柜前窗：k=200 N/m × 0.8 kg 窗重 → 静差 39 mm，目标 +0.16 只到
#     +0.12（probe_v09_body0.log 实测 +0.12，与 m·g/k 完全对上）。
#   - C1000 盖/压杆：k=4 N·m/rad 太软，11-27 批量取数停在 −70.53°（期望
#     −108.86°）。12-01 抬到 k=30/maxF=40 仍只能开到 −24.57° —— 顺序探针
#     （log_probe_c1000b）证明不是压杆互锁，而是重力/接触负载 ≈40 N·m
#     把 maxForce=40 顶满后盖就停住。抬到 k=200/maxF=400，静差 = 40/200
#     = 0.2 rad ≈ 11.5°；再加 damping 压住开盖过冲。
# 只动这三条到不了位的；其余 8 条已实测到限位（probe_v09_body0.log），不碰。
DRIVE_OVERRIDES = {
    "/World/TaskArea/Stations/ThermalCycler/joints/lid": {
        "drive:angular:physics:stiffness": 200.0,
        "drive:angular:physics:damping": 20.0,
        "drive:angular:physics:maxForce": 400.0,
    },
    "/World/TaskArea/Stations/ThermalCycler/joints/lid_lever": {
        "drive:angular:physics:stiffness": 60.0,
        "drive:angular:physics:damping": 6.0,
        "drive:angular:physics:maxForce": 80.0,
    },
    "/World/TaskArea/Stations/AClass/BiosafetyCabinet/Joints/sash": {
        "drive:linear:physics:stiffness": 2000.0,
        "drive:linear:physics:damping": 80.0,
        "drive:linear:physics:maxForce": 300.0,
    },
}


def collect(stage):
    small, small_col = [], []
    small_cap_col = []
    big, big_col = [], []
    cap, cap_col = [], []
    rack_col = []
    rotor_col = []
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if "PhysicsRigidBodyAPI" in prim.GetAppliedSchemas():
            if RX_SMALL.match(p):
                small.append(p)
            elif RX_50.match(p):
                big.append(p)
            elif RX_50_CAP.match(p):
                cap.append(p)
    # 第二遍按子树收碰撞体（上面那遍只收刚体）
    body_small = set(small)
    body_big = set(big)
    cap_roots = []
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if RX_50_CAP.match(p):
            cap_roots.append(p)
    cap_roots = tuple(p + "/" for p in cap_roots)
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if "PhysicsCollisionAPI" not in prim.GetAppliedSchemas():
            continue
        for b in body_small:
            if p.startswith(b + "/"):
                small_col.append(p)
                if RX_SMALL_CAP.match(p):
                    small_cap_col.append(p)
                break
        for b in body_big:
            if p.startswith(b + "/"):
                big_col.append(p)
                break
        for b in cap_roots:
            if p.startswith(b):
                cap_col.append(p)
                break
        if p.startswith(ROTOR_ROOT + "/"):
            rotor_col.append(p)
        if any(p.startswith(r + "/") for r in RACK_OFF_ROOTS):
            rack_col.append(p)
    return (small, small_col, small_cap_col, big, big_col,
            cap, cap_col, rack_col, rotor_col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    stage = Usd.Stage.Open(SCENE)
    (small, small_col, small_cap_col, big, big_col,
     cap, cap_col, rack_col, rotor_col) = collect(stage)
    print("1.5 mL 刚体 %d 支（碰撞体 %d 个，其中盖部 %d 个稍后关闭）"
          % (len(small), len(small_col), len(small_cap_col)))
    print("50 mL 刚体 %d 支（碰撞体 %d 个）" % (len(big), len(big_col)))
    print("50 mL 盖 %d 个（盖侧碰撞体 %d 个，全部压回静态/关碰撞）"
          % (len(cap), len(cap_col)))
    print("小管架碰撞关闭 %d 个" % len(rack_col))
    print("转子碰撞体:", rotor_col)
    # 60 支小管 + 10 支 50 mL 管（文档里的"20 支"= 10 管 + 10 盖）。
    if not (len(small) == 60 and len(small_cap_col) == 120
            and len(big) == 10 and len(cap) == 10):
        raise SystemExit(
            "刚体数不对：期望 60+120盖碰撞+10管+10盖，实测 %d+%d+%d+%d —— 场景变了，先核对"
            % (len(small), len(small_cap_col), len(big), len(cap)))

    if not args.write:
        for p in small[:2] + big[:2]:
            print("   将写", p)
        return 0

    # 先写临时文件再原子替换：v09 的 subLayers 里挂着现有补丁层，
    # 直接删+CreateNew 会撞 USD 的层注册表（A layer already exists）。
    tmp = PATCH[:-5] + "_new.usda"   # USD 按扩展名选格式，临时名必须也是 .usda
    if os.path.exists(tmp):
        os.remove(tmp)
    patch = Usd.Stage.CreateNew(tmp)
    UsdGeom = None  # noqa: F841  (patch 只写 over + 属性，不需要几何 API)

    def over(path):
        return patch.OverridePrim(path)

    def attr(prim, name, typename, value):
        a = prim.CreateAttribute(name, typename)
        a.Set(value)
        return a

    n = 0
    for p in small:
        pr = over(p)
        attr(pr, "physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool, True)
        attr(pr, "physics:centerOfMass", Sdf.ValueTypeNames.Float3,
             Gf.Vec3f(*COM_SMALL))
        n += 1
    for p in small_col:
        attr(over(p), "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, True)
        n += 1
    # 小管盖部碰撞关闭（放在 small_col 之后写，同层后写覆盖）：盖环 Ø15 mm >
    # 相邻管距 13.2 mm，理论互穿 1.8 mm/对（12 列全量审计确认），任何一列都可能
    # 被解算链式弹射（12-02 生产 v09 实测 C10/C11 两列 10 支以 ~24 m/s 飞出）。
    # 盖不是抓取目标，压掉无损；管身 Cylinder + BottomRim 保留。
    for p in small_cap_col:
        attr(over(p), "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, False)
        n += 1
    for p in big:
        pr = over(p)
        attr(pr, "physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool, True)
        attr(pr, "physics:mass", Sdf.ValueTypeNames.Float, MASS_50ML)
        attr(pr, "physics:centerOfMass", Sdf.ValueTypeNames.Float3,
             Gf.Vec3f(*COM_50ML))
        n += 1
    for p in big_col:
        attr(over(p), "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, True)
        n += 1
    # 盖压回"纯视觉"：2026-12-02 的 idle 自爆根因（docs 缺陷 12 附）。
    # 盖来自源资产 TubeWithCap.usd，只有 Tube_A01 的盖带 RigidBodyAPI 且 4 壳全开，
    # 其 ThreadCollision_Female 与管体 ThreadCollision_Male 按设计互锁、不能同场
    # 碰撞；补丁把管体变动态后两团动态螺纹出生互穿 → 反向解算喷射（±1.4e14 m 级）。
    # capoff 实验（2026-12-02）：压静态+关 4 壳后 big 族 30 帧零位移。
    for p in cap:
        attr(over(p), "physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool, False)
        n += 1
    for p in cap_col:
        attr(over(p), "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, False)
        n += 1
    for p in rack_col:
        attr(over(p), "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, False)
        n += 1
    for p in rotor_col:
        attr(over(p), "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, True)
        n += 1
    for jp, attrs in DRIVE_OVERRIDES.items():
        if not stage.GetPrimAtPath(jp):
            raise SystemExit("驱动增益补丁指向不存在的关节：%s —— 场景变了，先核对" % jp)
        pr = over(jp)
        for an, val in attrs.items():
            attr(pr, an, Sdf.ValueTypeNames.Float, val)
            n += 1

    patch.GetRootLayer().documentation = (
        "物理开关补丁（2026-12-01，12-02 修 idle 自爆）：管类刚体/碰撞启用、50 mL "
        "质量与质心、5430 转子碰撞启用、C1000/安全柜驱动增益；50 mL 盖一律压回"
        "静态纯视觉（A01 活盖螺纹互锁 = big 族自爆点火源）；小管架碰撞关闭"
        "（0.75 mm 格缝 + 首帧 1.4 mm 落差楔死 = small 族自爆源）。生成器 "
        "scripts/build_physics_patch_v01.py，别手改。")
    patch.GetRootLayer().Save()
    patch = None
    os.replace(tmp, PATCH)
    print("已写 %s（%d 条 override）" % (os.path.basename(PATCH), n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
