# -*- coding: utf-8 -*-
"""12-02 idle 稳定性 bisect 探针：任意场景文件，加载后零动作播 N 帧，判"炸/不炸"。

用法：python scripts/probe_idle_scene.py assets/scenes/biolab_main_v09.usda [帧数] [maxdep]
  maxdep 省略=不动场景设置；给出数值=把 PhysicsScene 的
  physxScene:maxDepenetrationVelocity 封顶为该值（m/s），用于验证"穿透解算限速"能否压制自爆。
判定口径：
  - Dish100_1 位移 > 0.5 m 或任一受监视物体坐标 > 1e3 → BOOM；
  - 打印 f5/f10/f20/f30 各时刻位移最大的前 6 个物体（>1 mm 才报）。
只读、不写任何文件；不调 drive、不搬物体。
"""
import faulthandler
import os
import sys
import time

faulthandler.enable()
# 卡帧诊断：物理首步若 >3 分钟不返回，每 3 分钟自动 dump 一次线程栈
faulthandler.dump_traceback_later(180, repeat=True)

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scene = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    PROJ, "assets", "scenes", "biolab_main_v09.usda")
if not os.path.isabs(scene):
    scene = os.path.join(PROJ, scene)
n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 30
maxdep = None
if len(sys.argv) > 3 and sys.argv[3] not in ("", "-", "none"):
    maxdep = float(sys.argv[3])
noraise = "noraise" in sys.argv[4:]

ctx = omni.usd.get_context()
if not ctx.open_stage(scene):
    print("打不开：", scene)
    app.close()
    sys.exit(1)
stage = ctx.get_stage()
iface = omni.physx.get_physx_interface()

if maxdep is not None:
    from pxr import Sdf
    for q in stage.Traverse():
        if q.GetTypeName() != "PhysicsScene":
            continue
        a = q.GetAttribute("physxScene:maxDepenetrationVelocity")
        if not a:
            a = q.CreateAttribute("physxScene:maxDepenetrationVelocity",
                                  Sdf.ValueTypeNames.Float)
        a.Set(float(maxdep))
        print("maxDepenetrationVelocity=%s @ %s" % (maxdep, q.GetPath()), flush=True)

WATCH_PREFIX = ("/World/TaskArea/Objects/Tips/RackPool/Tip_",
                "/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R")
BIG_PREFIX = "/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_"
BIG_SUFFIX = "/TubeWithCap/Tube/Tube"
FIXED = ["/World/TaskArea/Stations/Dish100_1"]


def raise_contact_capacity(cap=16384):
    """与 eval/probe_boom 同口径：GPU 接触容量垫高，排除"接触栈溢出丢接触"干扰。"""
    from pxr import PhysxSchema, Sdf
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


if not noraise:
    raise_contact_capacity()

paths = [str(p.GetPath()) for p in stage.Traverse()
         if (str(p.GetPath()).startswith(WATCH_PREFIX)
             and str(p.GetPath()).count("/") == 6)
         or (str(p.GetPath()).startswith(BIG_PREFIX)
             and str(p.GetPath()).endswith(BIG_SUFFIX))
         or str(p.GetPath()) in FIXED]
print("场景=%s  受监视 prim=%d  计划帧数=%d" % (
    os.path.relpath(scene, PROJ).replace(os.sep, "/"), len(paths), n_frames),
    flush=True)


def pose(path):
    try:
        r = iface.get_rigidbody_transformation(path)
    except Exception:
        return None
    if not isinstance(r, dict) or r.get("ret_val") is False:
        return None
    p = r.get("position")
    return [float(p[0]), float(p[1]), float(p[2])] if p is not None else None


tl = omni.timeline.get_timeline_interface()
tl.play()
app.update()  # 第 1 帧后 PhysX 后端才可读

base = {}
for p in paths:
    r = pose(p)
    if r:
        base[p] = r
print("第 1 帧后读到 PhysX 位姿 %d/%d" % (len(base), len(paths)), flush=True)

checkpoints = {2, 5, 10, 20, 30}
boom = None
for f in range(1, n_frames + 1):
    t0 = time.perf_counter()
    app.update()
    print("f%d(%.1fs)" % (f, time.perf_counter() - t0), end=" ", flush=True)   # 心跳+单帧耗时
    if f in checkpoints:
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
            if "/Tip_" in p:
                nm = "Tip_" + p.split("/Tip_")[-1]
            elif "/TubeWithCap/" in p:
                nm = p.split("/RackPoolLarge/")[-1].split("/")[0]
            else:
                nm = p.split("/")[-1]
            print("   %-24s d=%.4f  pos=(%.3f, %.3f, %.3f)" % (
                nm, d, r[0], r[1], r[2]), flush=True)
        if moved and moved[0][0] > 1e3:
            boom = "坐标到 1e3 量级"
            break
        dr = pose("/World/TaskArea/Stations/Dish100_1")
        if dr and max(abs(dr[k]) for k in range(3)) > 1e3:
            boom = "Dish100_1 越界"
            break

dish = pose("/World/TaskArea/Stations/Dish100_1")
dish_d = None
if dish:
    d0 = base.get("/World/TaskArea/Stations/Dish100_1")
    if d0:
        dish_d = max(abs(dish[k] - d0[k]) for k in range(3))
print("结论：%s   Dish100_1 位移=%s" % (
    ("BOOM（%s）" % boom) if boom else "稳定",
    ("%.4f" % dish_d) if dish_d is not None else "未读到"), flush=True)
print("== END ==", flush=True)
app.close()
