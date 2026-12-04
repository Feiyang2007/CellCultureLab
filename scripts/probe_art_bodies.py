"""ART 工位动态刚体的体检：位姿 NaN 的根因是"零几何 + 零质量"，这里把每个部件缺哪一样列清楚。

日志里的判据是 `Invalid PhysX transform detected for <prim>` 与
`possibly invalid inertia tensor of {1.0, 1.0, 1.0} and a negative mass` —— 两者都来自
PhysX 自动算惯量时既拿不到碰撞体形状、又没显式 physics:mass，于是把质量读成负值、
惯量退化成单位阵，第一步积分就 NaN。所以要看的是"这个刚体到底有没有可算惯量的形状"。

用法：
    D:/isaacsim-5.1.0/python.bat scripts/probe_art_bodies.py [--scene <usda>]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pxr_env  # noqa: E402

_pxr_env.bootstrap()
from pxr import Usd, UsdPhysics  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS = ["CentriMini", "VortexGenie2", "ThermalCycler"]


def shapes_under(prim):
    """刚体子树里所有能算惯量的几何（碰撞体优先，纯视觉也报出来）。"""
    out = []
    for d in Usd.PrimRange(prim):
        t = d.GetTypeName()
        if t in ("Mesh", "Cube", "Cylinder", "Sphere", "Capsule", "Cone", "BasisCurves"):
            col = d.HasAPI(UsdPhysics.CollisionAPI)
            size = None
            if t == "Cube":
                v = d.GetAttribute("size").Get()
                size = "size=%s" % (v,)
            elif t == "Cylinder" or t == "Capsule":
                size = "r=%s h=%s" % (d.GetAttribute("radius").Get(),
                                      d.GetAttribute("height").Get())
            elif t == "Mesh":
                size = "extent=%s" % (d.GetAttribute("extent").Get(),)
            out.append("%s:%s%s" % (t, "COL" if col else "visual", " " + size if size else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=os.path.join(PROJ, "assets", "scenes",
                                                    "biolab_main_v09.usda"))
    args = ap.parse_args()
    stage = Usd.Stage.Open(args.scene)
    if not stage:
        raise SystemExit("打不开 %s" % args.scene)

    joints = {}
    for prim in stage.TraverseAll():
        if prim.GetTypeName() == "RevoluteJoint" or prim.GetTypeName() == "PrismaticJoint":
            b1 = prim.GetRelationship("physics:body1").GetTargets()
            for t in b1:
                joints.setdefault(str(t), []).append(
                    "%s(%s)" % (prim.GetName(), prim.GetTypeName()))

    for st in STATIONS:
        root = stage.GetPrimAtPath("/World/TaskArea/Stations/%s/body" % st)
        if not root:
            print("!! 没有 /World/TaskArea/Stations/%s/body" % st)
            continue
        print("=== %s ===" % st)
        for child in root.GetChildren():
            p = child
            mass = p.GetAttribute("physics:mass").Get()
            dens = p.GetAttribute("physics:density").Get()
            rb = p.HasAPI(UsdPhysics.RigidBodyAPI)
            col = p.HasAPI(UsdPhysics.CollisionAPI)
            sh = shapes_under(p)
            colsh = [s for s in sh if ":COL" in s]
            print("  %-16s rigid=%-5s mass=%-8s density=%-8s 碰撞形状=%d 几何=%d %s" % (
                p.GetName(), rb, mass, dens, len(colsh), len(sh),
                "|".join(colsh[:3]) or "|".join(sh[:3]) or "无"))
            for s in sh[3:6]:
                print("      +%s" % s)
            print("      碰撞API自身=%s 关节=%s 可见性=%s" % (
                col, joints.get(str(p.GetPath()), []),
                p.GetAttribute("visibility").Get()))


if __name__ == "__main__":
    main()
