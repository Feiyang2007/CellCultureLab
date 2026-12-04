# -*- coding: utf-8 -*-
"""12-02 交叉验证探针：加载场景播若干帧后暂停，用 PhysX 场景查询直接列出
指定物体的重叠命中（谁碰谁），不依赖"谁先动"的混沌推断。

用法：
  python scripts/probe_overlap_v01.py <scene> [暂停前帧数=2] [查询半径m=0.02]

默认查询名单：前 5 支小管 + 1 支大管 + 2 个枪头；命中会打印对方碰撞体路径。
只读，不写任何文件。
"""
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scene = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    PROJ, "assets", "scenes", "biolab_main_v09.usda")
if not os.path.isabs(scene):
    scene = os.path.join(PROJ, scene)
n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 2
radius = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02

ctx = omni.usd.get_context()
if not ctx.open_stage(scene):
    print("打不开：", scene)
    app.close()
    sys.exit(1)
stage = ctx.get_stage()
iface = omni.physx.get_physx_interface()
sq = omni.physx.get_physx_scene_query_interface()

tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(n_frames):
    app.update()
tl.pause()
app.update()

TARGETS = ["/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R00_C00",
           "/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R00_C01",
           "/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R01_C01",
           "/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R04_C11",
           "/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R03_C05",
           "/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_A01/TubeWithCap/Tube/Tube",
           "/World/TaskArea/Objects/Tips/RackPool/Tip_C05",
           "/World/TaskArea/Objects/Tips/RackPool/Tip_E05"]


def pose(path):
    try:
        r = iface.get_rigidbody_transformation(path)
    except Exception:
        return None
    if not isinstance(r, dict) or r.get("ret_val") is False:
        return None
    p = r.get("position")
    return [float(p[0]), float(p[1]), float(p[2])] if p is not None else None


print("== 场景 %s，播 %d 帧后暂停，球查询半径 %.1f mm" % (
    os.path.basename(scene), n_frames, radius * 1000), flush=True)
for t in TARGETS:
    p = pose(t)
    print("\n-- 目标 %s  pos=%s" % (t.split('/')[-3] + '/' + t.split('/')[-1] if '/TubeWithCap/' in t else t.split('/')[-1],
                                  ("(%.3f, %.3f, %.3f)" % tuple(p)) if p else "未读到"), flush=True)
    if not p:
        continue
    hits = []
    try:
        def _report(h):
            hits.append(h)
            return True
        sq.overlap_sphere(radius, carb.Float3(p[0], p[1], p[2]), _report, False)
    except Exception as e:
        print("   overlap_sphere 失败:", e, flush=True)
        continue
    seen = 0
    for h in hits:
        cp = getattr(h, "collision", None)
        if cp is None and isinstance(h, dict):
            cp = h.get("collision")
        if not cp:
            continue
        cp = str(cp)
        if cp.startswith(t):
            continue
        print("   命中:", cp, flush=True)
        seen += 1
        if seen >= 30:
            print("   ...（截断）", flush=True)
            break
    if seen == 0:
        print("   (半径内无其它碰撞体)", flush=True)
print("\n== END ==", flush=True)
app.close()
