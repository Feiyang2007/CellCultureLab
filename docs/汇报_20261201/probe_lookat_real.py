"""CPU：从 eval_task_goal.py 里把 _cam_home/_lookat 两段真源码 exec 出来跑，
不 import 整个模块（它顶层会起 SimulationApp）。用真源码而不是抄公式，
是因为上一版探针和实现各写各的，实现修好了探针还在验旧公式。"""
import argparse, ast, io, os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "scripts"))
import _pxr_env; _pxr_env.bootstrap()
from pxr import Usd, UsdGeom
import numpy as np

PJ = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
SRC = os.path.join(PJ, "scripts", "eval_task_goal.py")
W, H, FL, APW, APH = 1200, 800, 18.1475, 20.955, 15.29
tree = ast.parse(io.open(SRC, encoding="utf8").read())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Recorder")
want = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_cam_home"]
want += [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_lookat"]
print("取到函数：", [getattr(n, "name", "?") for n in want])
NS = {"ARGS": argparse.Namespace(rec_size="800x1200"), "CAM_HOME": {}, "np": np}
exec(compile(ast.Module(body=want, type_ignores=[]), SRC, "exec"), NS)
_lookat = NS["_lookat"]


def world(st, p):
    t = UsdGeom.Xformable(st.GetPrimAtPath(p)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()).ExtractTranslation()
    return np.array([float(t[i]) for i in range(3)])


def run(cam_name, subs, half):
    st = Usd.Stage.Open(os.path.join(PJ, "assets", "scenes", "biolab_main_v09.usda"))
    cp = "/World/TaskArea/Helpers/Cameras/Global/" + cam_name
    hits = [str(p.GetPath()) for p in st.Traverse() if any(s in str(p.GetPath()) for s in subs)]
    if not hits:
        print("   !! %s 找不到" % subs); return
    centroid = None
    if len(hits) > 1:
        pts = [world(st, h) for h in hits]
        centroid = [float(np.mean([q[i] for q in pts])) for i in range(3)]
    NS["CAM_HOME"].clear()
    _lookat(None, st, cp, hits[0], half, centroid)
    M = UsdGeom.Xformable(st.GetPrimAtPath(cp)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    A = np.array([[M.GetRow3(i)[j] for j in range(3)] for i in range(3)], float)
    P = np.array([float(M.ExtractTranslation()[i]) for i in range(3)], float)
    for p in hits:
        q = world(st, p); d = A @ (q - P)
        u = 0.5 + d[0] / -d[2] * FL / APW; v = 0.5 - d[1] / -d[2] * FL / APH
        print("   %-42s depth=%5.2f px=(%5.0f,%5.0f) %s"
              % (p.rsplit("/", 1)[-1], -d[2], W * u, H * v,
                 "框内" if 0 <= W * u < W and 0 <= H * v < H else "!! 出框"))


for cam in ["global_pipette_camera", "global_centrifuge_camera", "global_tube_camera"]:
    for half in (0.25, 0.35):
        print("\n%s  aim=cnt_lid+TraySlot  half=%.2f" % (cam, half))
        run(cam, ["cnt_lid", "TraySlot"], half)
