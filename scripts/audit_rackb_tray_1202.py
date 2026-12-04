# -*- coding: utf-8 -*-
"""12-02 全量 reachable 复盘用离线审计（pxr-only，不开 Isaac）：
  1) TubeRack_B（B 号大管架）结构：槽锚点世界坐标 vs 实际孔/柱几何；
     50 mL 管 Ø29.1 能否过孔（object_05 / long_horizon_03 的 dz +2.5/+5.7 cm 待解释）。
  2) CellCounter 样品托 TraySlot 子树 + AABB（long_horizon_07 弹飞点）。
  3) CryoBox25/cryo_lid 与 CellCounter/cnt_lid 关节的 drive 现值
     （weak-drive 定级：travel 4.9 mm / 100 mm、-35.9° / -100°）。

用法：D:/IsaacSim5/env/Scripts/python.exe scripts/audit_rackb_tray_1202.py
只读，不写文件。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _pxr_env  # noqa: E402

_pxr_env.bootstrap()
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

PROJ = os.path.dirname(HERE)
SCENE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")

stage = Usd.Stage.Open(SCENE)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])


def world_aabb(path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        return None
    return (r.GetMin(), r.GetMax())


def dump_tree(root, max_depth=3, root_depth=0):
    prim = stage.GetPrimAtPath(root)
    if not prim:
        print("  (不存在)", root)
        return
    for p in Usd.PrimRange(prim):
        d = len(str(p.GetPath()).split("/")) - len(root.split("/"))
        if d > max_depth:
            continue
        bb = world_aabb(str(p.GetPath()))
        tag = ""
        if bb:
            mn, mx = bb
            tag = ("  min=(%.4f,%.4f,%.4f) max=(%.4f,%.4f,%.4f)"
                   % (mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]))
        api = ""
        if "PhysicsCollisionAPI" in p.GetAppliedSchemas():
            api += " [COL]"
        if "PhysicsRigidBodyAPI" in p.GetAppliedSchemas():
            api += " [RB]"
        print("  " * d + p.GetName() + " (%s)%s%s" % (p.GetTypeName(), api, tag))


print("=" * 30, "1) TubeRack_B 树", "=" * 30)
dump_tree("/World/TaskArea/Fixtures/TubeRack_B", max_depth=4)

print()
print("=" * 30, "2) A/B 槽锚点世界位", "=" * 30)
for slot in ("A05", "B02", "B03", "B04"):
    for rack in ("TubeRack", "TubeRack_B"):
        p = "/World/TaskArea/Fixtures/%s/SlotAnchorsLarge/Slot_%s" % (rack, slot)
        prim = stage.GetPrimAtPath(p)
        if not prim:
            continue
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = m.ExtractTranslation()
        print("  %-40s → (%.4f, %.4f, %.4f)" % (rack + "/Slot_" + slot, t[0], t[1], t[2]))

print()
print("=" * 30, "3) 50 mL 管 A05 树", "=" * 30)
dump_tree("/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_A05", max_depth=5)

print()
print("=" * 30, "4) CellCounter 样品托", "=" * 30)
dump_tree("/World/TaskArea/Stations/AClass/CellCounter", max_depth=3)

print()
print("=" * 30, "5) 关节 drive 现值", "=" * 30)
for jp in ("/World/TaskArea/Stations/AClass/CryoBox25/cryo_lid",
           "/World/TaskArea/Stations/AClass/CellCounter/cnt_lid",
           "/World/TaskArea/Stations/AClass/LN2Dewar/dewar_lid",
           "/World/TaskArea/Stations/ThermalCycler/joints/lid"):
    prim = stage.GetPrimAtPath(jp)
    if not prim:
        print("  (不存在)", jp)
        continue
    print(" ", jp, " type=", prim.GetTypeName())
    for a in prim.GetAttributes():
        nm = a.GetName()
        if "drive:" in nm or nm.startswith("physics:") or nm.startswith("physxJoint:"):
            print("     %-46s = %s" % (nm, a.Get()))
