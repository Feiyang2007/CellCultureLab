# -*- coding: utf-8 -*-
"""盘点 v09 组合场景里**全部生效**碰撞体的世界包围盒（离线 pxr，CPU）。

用途：task_defs.py 的两个几何修正要查"目标 XY 正下方的最高承托面"和
"容器内壁的净空格心"，离线先把 4.5k 个碰撞体算好，别在生成时反复开 stage。

口径（与 docs/题面规格缺陷定位_20261201.md 第三节一致）：
  - 只收挂 PhysicsCollisionAPI 且 physics:collisionEnabled != False 的 prim；
  - 世界盒优先用 UsdGeom.BBoxCache；量不出来时用 Mesh.points 顶点补算；
  - 记录 owner = 最近的带 RigidBodyAPI 的祖先（null = 纯静态体），
    生成器据此区分"可搬走的耗材"和"世界结构"。

用法：
    D:/IsaacSim5/env/Scripts/python.exe scripts/collect_colliders_world.py
输出：outputs/task_suite/colliders_v09_world.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _pxr_env  # noqa: E402

_pxr_env.bootstrap()
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

PROJ = os.path.dirname(HERE)
SCENE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")
OUT = os.path.join(PROJ, "outputs", "task_suite", "colliders_v09_world.json")


def world_aabb(prim, cache):
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if not rng.IsEmpty():
        lo, hi = rng.GetMin(), rng.GetMax()
        return [lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]]
    # Mesh 顶点兜底（少数分片碰撞网格没有 extent/包围盒缓存）
    if prim.GetTypeName() in ("Mesh", "Points"):
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if pts:
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            lo = [1e9, 1e9, 1e9]
            hi = [-1e9, -1e9, -1e9]
            for p in pts:
                w = xf.Transform(Gf.Vec3d(p[0], p[1], p[2]))
                for i in range(3):
                    lo[i] = min(lo[i], w[i])
                    hi[i] = max(hi[i], w[i])
            return lo, hi
    return None


def owner_body(prim):
    p = prim
    while p and p.IsValid():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(p.GetPath())
        p = p.GetParent()
    return None


def main():
    stage = Usd.Stage.Open(SCENE)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                              [UsdGeom.Tokens.default_])
    rec = []
    no_box = []
    n_disabled = 0
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if "PhysicsCollisionAPI" not in prim.GetAppliedSchemas():
            continue
        en = prim.GetAttribute("physics:collisionEnabled")
        if en and en.Get() is False:
            n_disabled += 1
            continue
        box = world_aabb(prim, cache)
        if box is None:
            no_box.append(str(prim.GetPath()))
            continue
        rec.append({
            "path": str(prim.GetPath()),
            "min": [round(v, 6) for v in box[0]],
            "max": [round(v, 6) for v in box[1]],
            "owner": owner_body(prim),
        })
    payload = {
        "scene": os.path.relpath(SCENE, PROJ).replace("\\", "/"),
        "n_enabled": len(rec),
        "n_disabled": n_disabled,
        "n_no_box": len(no_box),
        "no_box_sample": no_box[:10],
        "colliders": rec,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print("生效碰撞体 %d（禁用 %d，量不出包围盒 %d）" % (len(rec), n_disabled, len(no_box)))
    print("→", os.path.relpath(OUT, PROJ).replace("\\", "/"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
