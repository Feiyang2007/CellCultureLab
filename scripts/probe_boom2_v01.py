# -*- coding: utf-8 -*-
"""12-02 震中定位 v2：v09+补丁场景"开局自爆"的第一批飞行物是谁。

v1 教训：tl.play() 之前 get_rigidbody_transformation 一律读空（0/4898），
"0 移动"是假象。v2 口径：
  - 播 1 帧后建立基线（PhysX 已同步），逐帧找位移 > 1 mm 的枪头/Dish/Tube_B03；
  - 另与 USD 授权(初始)位姿对照，抓"第 1 帧就跳走"的点火者；
  - 不调 drive、不搬物体。只读。

用法：D:/IsaacSim5/env/Scripts/python.exe scripts/probe_boom2_v01.py
"""
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import PhysxSchema, Sdf, Usd, UsdGeom  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")

ctx = omni.usd.get_context()
if not ctx.open_stage(SCENE):
    print("打不开：", SCENE)
    app.close()
    sys.exit(1)
stage = ctx.get_stage()
iface = omni.physx.get_physx_interface()
tl = omni.timeline.get_timeline_interface()


def raise_contact_capacity(cap=16384):
    sizes = {"gpuTotalAggregatePairsCapacity": cap,
             "gpuFoundLostAggregatePairsCapacity": cap,
             "gpuCollisionStackSize": 536870912}
    for q in stage.Traverse():
        if q.GetTypeName() != "PhysicsScene":
            continue
        for nm, val in sizes.items():
            api = PhysxSchema.PhysxSceneAPI.Apply(q)
            meth = getattr(api, "Create" + nm[0].upper() + nm[1:] + "Attr", None)
            if meth is not None:
                meth(val)
            a = q.GetAttribute("physxScene:" + nm)
            if not a:
                a = q.CreateAttribute("physxScene:" + nm, Sdf.ValueTypeNames.UInt)
            a.Set(val)


def pose(path):
    try:
        r = iface.get_rigidbody_transformation(path)
    except Exception:
        return None
    if not isinstance(r, dict) or r.get("ret_val") is False:
        return None
    p = r.get("position")
    return [float(p[0]), float(p[1]), float(p[2])] if p is not None else None


def usd_pos(path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    try:
        return list(xf.GetLocalToWorldTransform(prim).ExtractTranslation())
    except Exception:
        return None


raise_contact_capacity()

FIXED = ["/World/TaskArea/Stations/Dish100_1",
         "/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_B03/TubeWithCap/Tube/Tube"]
# 只留顶层 Tip_ 枪头（RackPool 下每个 Tip_A01 无子级 rigid prim）
tips = sorted(str(p.GetPath()) for p in stage.Traverse()
              if str(p.GetPath()).startswith("/World/TaskArea/Objects/Tips/RackPool/Tip_")
              and str(p.GetPath()).count("/") == 6)
watch = tips + FIXED
print("顶层枪头数 %d，watch 合计 %d" % (len(tips), len(watch)), flush=True)

# USD 授权位姿（play 前，作为"初始真值"）
auth = {p: usd_pos(p) for p in watch}

tl.play()
app.update()  # 第 1 帧：PhysX 开始算

base = {}
for p in watch:
    r = pose(p)
    if r:
        base[p] = r
print("第 1 帧后读到 PhysX 位姿 %d/%d" % (len(base), len(watch)), flush=True)

# 与授权位姿比：第 1 帧就跳走的（> 1 mm）
jump1 = []
for p, b in base.items():
    a0 = auth.get(p)
    if not a0:
        continue
    d = max(abs(b[k] - a0[k]) for k in range(3))
    if d > 1e-3:
        jump1.append((d, p, b))
jump1.sort(reverse=True)
print("-- 第 1 帧相对授权位姿就动了的 %d 个" % len(jump1), flush=True)
for d, p, r in jump1[:10]:
    print("   %-24s d=%.4f  pos=(%.3f, %.3f, %.3f)" % (
        p.split("/Tip_")[-1] if "/Tip_" in p else p.split("/")[-1],
        d, r[0], r[1], r[2]), flush=True)

for f in range(2, 13):
    app.update()
    moved = []
    for p, b0 in base.items():
        r = pose(p)
        if r is None:
            continue
        d = max(abs(r[k] - b0[k]) for k in range(3))
        if d > 1e-3:
            moved.append((d, p, r))
    moved.sort(reverse=True)
    print("-- 帧 %d：动了的 %d 个" % (f, len(moved)), flush=True)
    for d, p, r in moved[:8]:
        print("   %-24s d=%.4f  pos=(%.3f, %.3f, %.3f)" % (
            p.split("/Tip_")[-1] if "/Tip_" in p else p.split("/")[-1],
            d, r[0], r[1], r[2]), flush=True)
    if moved and moved[0][0] > 1e3:
        print("   已出现公里级弹飞，停止逐帧跟踪", flush=True)
        break

print("== END ==", flush=True)
app.close()
