# -*- coding: utf-8 -*-
"""把 biolab_physics_patch_v01.usda 按对象族拆成变体层，用于自爆源二分。

族划分（按 prim 路径前缀）：
  small  → /World/TaskArea/Objects/CentrifugeTubes/         （60 支 1.5 mL：刚体+CoM+碰撞）
  big    → /World/TaskArea/Objects/Tubes/RackPoolLarge/     （10 支 50 mL：刚体+质量+CoM+碰撞）
  rotor  → /World/TaskArea/Equipment/Centrifuge/Rotor       （5430 转子碰撞启用）
  drives → /World/TaskArea/Stations/                        （三个驱动增益，与自由刚体无关）

用法：
    python scripts/split_patch_v01.py            # 打印各变体条数
    python scripts/split_patch_v01.py --write    # 落盘 _bisect_patch_<族>.usda
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _pxr_env  # noqa: E402

_pxr_env.bootstrap()
from pxr import Sdf  # noqa: E402

PROJ = os.path.dirname(HERE)
SCENE_DIR = os.path.join(PROJ, "assets", "scenes")
PATCH = os.path.join(SCENE_DIR, "biolab_physics_patch_v01.usda")

FAMILIES = {
    "small": "/World/TaskArea/Objects/CentrifugeTubes/",
    "big": "/World/TaskArea/Objects/Tubes/RackPoolLarge/",
    "rotor": "/World/TaskArea/Equipment/Centrifuge/Rotor",
    "drives": "/World/TaskArea/Stations/",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    src = Sdf.Layer.FindOrOpen(PATCH)
    paths = []

    # 直接遍历所有 spec：凡带属性的 prim spec 都收
    def walk(path):
        sp = src.GetPrimAtPath(path)
        if sp is None:
            return
        if sp.attributes:
            paths.append(path)
        for ch in sp.nameChildren:
            walk(ch.path if hasattr(ch, "path") else path.AppendChild(ch))
    for prim in src.rootPrims:
        walk(prim.path)

    paths = sorted(set(str(p) for p in paths))
    print("补丁内带属性的 prim: %d" % len(paths))
    for fam, pre in FAMILIES.items():
        hits = [p for p in paths if p.startswith(pre)]
        print("  %-7s %3d 个" % (fam, len(hits)))
        if not hits:
            raise SystemExit("族 %s 为空 —— 路径对不上" % fam)
        if not args.write:
            continue
        out = os.path.join(SCENE_DIR, "_bisect_patch_%s.usda" % fam)
        if os.path.exists(out):
            os.remove(out)
        dst = Sdf.Layer.CreateNew(out)
        Sdf.CreatePrimInLayer(dst, "/")
        for p in hits:
            dst_path = Sdf.Path(p)
            parent = dst_path.GetParentPath()
            # 逐级建父 prim
            chain = []
            q = parent
            while q and str(q) != "/":
                chain.append(q)
                q = q.GetParentPath()
            for q in reversed(chain):
                if dst.GetPrimAtPath(q) is None:
                    Sdf.CreatePrimInLayer(dst, q)
            if dst.GetPrimAtPath(dst_path) is None:
                Sdf.CreatePrimInLayer(dst, dst_path)
            Sdf.CopySpec(src, dst_path, dst, dst_path)
        dst.Save()
        print("   已写", os.path.basename(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
