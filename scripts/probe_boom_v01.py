# -*- coding: utf-8 -*-
"""12-02 弹飞定位探针：v09+补丁场景里，谁在什么时候把东西弹飞。

冒烟两轮的弹飞坐标逐位相同 ⇒ 确定性结构力，不是残留速度。四段实验一次跑完：
  段0 idle 120 帧          —— 开局有没有东西自己飞（12-01 首轮日志里 Tip_E05/G02
                              在加载后 79 s 就有超远坐标警告，先确认是不是开局自带）；
  段1 sash  drive 0.16 m   —— stop 写 target → play 240 帧，看安全柜玻璃门扫没扫到
                              柜内的 RackPool 枪头（12-01 那轮 travel 读 0.0，本轮
                              改成 stop 时序后是否会真动、动了会不会撞）；
  段2 door  −100°          —— 孵箱门甩开时 Dish100_1 有没有被带飞；
  段3 arc 搬 Dish100_1     —— 按 eval 的 36 帧抬-平移-落 + 驻留 + wake，逐 5 帧
                              打印，终点越界/弹飞就能看到起飞帧。

用法：D:/IsaacSim5/env/Scripts/python.exe scripts/probe_boom_v01.py
"""
import math
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.timeline  # noqa: E402
import omni.physx  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")

ctx = omni.usd.get_context()
if not ctx.open_stage(SCENE):
    print("打不开：", SCENE)
    app.close()
    sys.exit(1)
stage = ctx.get_stage()
tl = omni.timeline.get_timeline_interface()
iface = omni.physx.get_physx_interface()

DISH = "/World/TaskArea/Stations/Dish100_1"
TIP_E05 = "/World/TaskArea/Objects/Tips/RackPool/Tip_E05"
TIP_G02 = "/World/TaskArea/Objects/Tips/RackPool/Tip_G02"
TIP_B12 = "/World/TaskArea/Objects/Tips/RackPool/Tip_B12"
SASH = "/World/TaskArea/Stations/AClass/BiosafetyCabinet/Joints/sash"
DOOR = "/World/TaskArea/Stations/AClass/Co2Incubator/Joints/door"
GOAL = [-1.87, -0.14, 1.0777]


def raise_contact_capacity(cap=16384):
    from pxr import Sdf
    try:
        from pxr import PhysxSchema
    except Exception:
        PhysxSchema = None
    sizes = {"gpuTotalAggregatePairsCapacity": cap,
             "gpuFoundLostAggregatePairsCapacity": cap,
             "gpuCollisionStackSize": 536870912}
    got = {}
    for q in stage.Traverse():
        if q.GetTypeName() != "PhysicsScene":
            continue
        vals = {}
        for nm, val in sizes.items():
            if PhysxSchema is not None:
                api = PhysxSchema.PhysxSceneAPI.Apply(q)
                meth = getattr(api, "Create" + nm[0].upper() + nm[1:] + "Attr", None)
                if meth is not None:
                    meth(val)
            a = q.GetAttribute("physxScene:" + nm)
            if not a:
                a = q.CreateAttribute("physxScene:" + nm, Sdf.ValueTypeNames.UInt)
            a.Set(val)
            vals[nm] = a.Get()
        got[str(q.GetPath())] = vals
    return got


def pose(path):
    try:
        r = iface.get_rigidbody_transformation(path)
    except Exception:
        return None
    if not isinstance(r, dict) or r.get("ret_val") is False:
        return None
    p = r.get("position")
    return list(p) if p is not None else None


def fmt(p):
    if p is None:
        return "None"
    flag = " BOOM" if max(abs(v) for v in p) > 1e3 else ""
    return "(%.3f, %.3f, %.3f)%s" % (p[0], p[1], p[2], flag)


def report(tag):
    print("%-22s Dish=%s B12=%s E05=%s G02=%s" % (
        tag, fmt(pose(DISH)), fmt(pose(TIP_B12)), fmt(pose(TIP_E05)), fmt(pose(TIP_G02))))


def go(n, every=30, tag=""):
    for i in range(n):
        app.update()
        if (i + 1) % every == 0:
            report("%s f%03d" % (tag, i + 1))


def xf_world(path):
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    prim = stage.GetPrimAtPath(path)
    return list(xf.GetLocalToWorldTransform(prim).ExtractTranslation())


def place_world(path, xyz):
    prim = stage.GetPrimAtPath(path)
    cur = xf_world(path)
    delta = [xyz[k] - cur[k] for k in range(3)]
    a = prim.GetAttribute("xformOp:translate")
    base = a.Get() if a and a.IsValid() and a.Get() is not None else Gf.Vec3d(0, 0, 0)
    a.Set(Gf.Vec3d(base[0] + delta[0], base[1] + delta[1], base[2] + delta[2]))


def wake(path):
    from pxr import PhysicsSchemaTools, UsdUtils
    cache = UsdUtils.StageCache().Get()
    sid = int(cache.GetId(stage).ToLongInt())
    bid = int(PhysicsSchemaTools.sdfPathToInt(path))
    iface.wake_up(sid, bid)


raise_contact_capacity()
tl.play()

print("== 段0 idle 120 帧 ==")
go(120, tag="idle")

print("== 段1 sash open 0.16（stop 写 target）==")
tl.stop()
prim = stage.GetPrimAtPath(SASH)
a = prim.GetAttribute("drive:linear:physics:targetPosition") if prim else None
print("sash attr ok=", bool(a and a.IsValid()))
if a and a.IsValid():
    a.Set(0.16)
tl.play()
go(240, tag="sash")

print("== 段2 incubator door -100° ==")
tl.stop()
prim = stage.GetPrimAtPath(DOOR)
a = prim.GetAttribute("drive:angular:physics:targetPosition") if prim else None
print("door attr ok=", bool(a and a.IsValid()))
if a and a.IsValid():
    a.Set(-100.0)
tl.play()
go(180, tag="door")

print("== 段3 arc 搬 Dish -> %s ==" % fmt(GOAL))
prim = stage.GetPrimAtPath(DISH)
kin = prim.GetAttribute("physics:kinematicEnabled")
start = pose(DISH)
print("arc start=", fmt(start), "kin attr=", bool(kin and kin.IsValid()))
if start and kin and kin.IsValid():
    kin.Set(True)
    top0 = [start[0], start[1], start[2] + 0.06]
    top1 = [GOAL[0], GOAL[1], GOAL[2] + 0.06]
    end = [GOAL[0], GOAL[1], GOAL[2] + 0.02]
    legs = [(start, top0), (top0, top1), (top1, end)]
    for li, (p0, p1) in enumerate(legs):
        for i in range(1, 13):
            t = i / 12.0
            place_world(DISH, [p0[k] + (p1[k] - p0[k]) * t for k in range(3)])
            app.update()
        report("arc leg%d" % li)
    for _ in range(2):
        place_world(DISH, end)
        app.update()
    report("arc 驻留后")
    kin.Set(False)
    app.update()
    wake(DISH)
    report("arc wake 后")
    go(60, every=10, tag="arc settle")

print("== END ==")
app.close()
