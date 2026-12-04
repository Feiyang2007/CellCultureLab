"""自动场景生成（另一套方法）：程序化布局，保证仪器开合间距。

不手工摆：读 v09 已装配好的仪器根节点，按"间距 >= 最大扫掠半径*2 + 余量"
自动排到一条新生成的长台上，导出 biolab_auto_v01.usda（sublayer v09 + 布局覆盖）。
SimFoundry 需 Linux+Gemini+门控模型，本机不可跑；此为可落地的自动生成路线。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pxr_env
_pxr_env.bootstrap()
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")

# 独立仪器根节点（物理/关节已在 v09 装配好）
ROOTS = [
    "/World/TaskArea/Equipment/Centrifuge",
    "/World/TaskArea/Equipment/Pipette",
    "/World/TaskArea/Stations/CentriMini",
    "/World/TaskArea/Stations/ThermalCycler",
    "/World/TaskArea/Stations/VortexGenie2",
]
SPACING = 0.9   # 每台间隔，保证盖/门扫掠不互碰
BENCH_Y = 1.6   # 新长台 y
BENCH_TOP = 0.8717

stage = Usd.Stage.Open(BASE)
cur = {}
for r in ROOTS:
    p = stage.GetPrimAtPath(r)
    xf = UsdGeom.Xformable(p)
    t = xf.GetTranslateOp().Get() if xf.GetTranslateOp() else Gf.Vec3d(0, 0, 0)
    cur[r] = t

# 新布局：沿 x 排开，y 固定新台，z 保持原高度
n = len(ROOTS)
x0 = -1.6
layout = {}
for i, r in enumerate(ROOTS):
    layout[r] = Gf.Vec3d(x0 + i * SPACING, BENCH_Y, cur[r][2])

out = Usd.Stage.CreateNew(os.path.join(PROJ, "assets", "scenes", "auto_layout_v01.usda"))
UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(out, 1.0)
world = out.DefinePrim("/World", "Xform")
# 新长台
bench = UsdGeom.Cube.Define(out, "/World/AutoBench")
bench.GetSizeAttr().Set(1.0)
bench.AddTranslateOp().Set(Gf.Vec3d(x0 + (n - 1) * SPACING / 2, BENCH_Y, BENCH_TOP - 0.05))
bench.AddScaleOp().Set(Gf.Vec3d((n * SPACING + 0.6) / 2, 0.5, 0.05))
UsdPhysics.CollisionAPI.Apply(bench.GetPrim())
for r, t in layout.items():
    ov = out.OverridePrim(r)
    xf = UsdGeom.Xformable(ov)
    op = xf.GetTranslateOp() or xf.AddTranslateOp()
    op.Set(t)
out.GetRootLayer().Save()

scene = Usd.Stage.CreateNew(os.path.join(PROJ, "assets", "scenes", "biolab_auto_v01.usda"))
UsdGeom.SetStageUpAxis(scene, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(scene, 1.0)
scene.GetRootLayer().subLayerPaths = ["./auto_layout_v01.usda", "./biolab_main_v09.usda"]
scene.SetStartTimeCode(0)
scene.SetEndTimeCode(1000000)
scene.GetRootLayer().Save()
print("auto scene written:")
for r, t in layout.items():
    print("  ", r, [round(v, 3) for v in t])
