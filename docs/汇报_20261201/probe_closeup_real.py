"""CPU：把 eval_task_goal.py 里 _cam_home/_closeup/_lookat 的真源码 exec 出来比两种取景。
注意 Usd.Stage.Open 同一个路径会命中 stage 缓存，所以下面只开一次档、
每种取景前先把相机三个作者值还原回去，否则第二个模式吃到第一个模式写过的焦距。"""
import argparse, ast, io, os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "scripts"))
import _pxr_env; _pxr_env.bootstrap()
from pxr import Usd, UsdGeom, Gf
import numpy as np

PJ = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
SRC = os.path.join(PJ, "scripts", "eval_task_goal.py")
W, H, APW, APH = 1200, 800, 20.955, 15.29
tree = ast.parse(io.open(SRC, encoding="utf8").read())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Recorder")
want = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_cam_home"]
want += [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_closeup", "_lookat")]
ARGS = argparse.Namespace(rec_size="800x1200", cam_closeup=0.30, cam_fl=0.0, cam_lookat=0.0)
NS = {"ARGS": ARGS, "CAM_HOME": {}, "np": np}
exec(compile(ast.Module(body=want, type_ignores=[]), SRC, "exec"), NS)
st = Usd.Stage.Open(os.path.join(PJ, "assets", "scenes", "biolab_main_v09.usda"))


def ops(cp):
    return {o.GetOpName(): o for o in UsdGeom.Xformable(st.GetPrimAtPath(cp)).GetOrderedXformOps()}


def world(p):
    t = UsdGeom.Xformable(st.GetPrimAtPath(p)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()).ExtractTranslation()
    return np.array([float(t[i]) for i in range(3)])


CAM = {}
for nm in ["global_pipette_camera", "global_centrifuge_camera", "global_tube_camera"]:
    cp = "/World/TaskArea/Helpers/Cameras/Global/" + nm
    o = ops(cp)
    CAM[cp] = {"tr": Gf.Vec3d(o["xformOp:translate"].Get()),
               "rot": o["xformOp:rotateYXZ"].Get(),
               "fl": float(st.GetPrimAtPath(cp).GetAttribute("focalLength").Get())}


def restore():
    for cp, h in CAM.items():
        o = ops(cp)
        o["xformOp:translate"].Set(h["tr"])
        o["xformOp:rotateYXZ"].Set(h["rot"])
        st.GetPrimAtPath(cp).GetAttribute("focalLength").Set(h["fl"])
    NS["CAM_HOME"].clear()


def report(cp, hits, tag):
    M = UsdGeom.Xformable(st.GetPrimAtPath(cp)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    A = np.array([[M.GetRow3(i)[j] for j in range(3)] for i in range(3)], float)
    P = np.array([float(M.ExtractTranslation()[i]) for i in range(3)], float)
    fl = float(st.GetPrimAtPath(cp).GetAttribute("focalLength").Get())
    ok = 0
    for p in hits:
        d = A @ (world(p) - P)
        u, v = 0.5 + d[0] / -d[2] * fl / APW, 0.5 - d[1] / -d[2] * fl / APH
        inside = 0 <= W * u < W and 0 <= H * v < H
        ok += inside
        print("     %-24s depth=%5.2f px=(%5.0f,%5.0f) %s  物体宽 %.0f px"
              % (p.rsplit("/", 1)[-1], -d[2], W * u, H * v, "框内" if inside else "!! 出框",
                 0.1 * (0.5 * W) / max(1e-6, 0.5 * 20.955 / fl * -d[2])))
    print("   [%s] 机位 %s 焦距 %.2f → %d/%d 在框内" % (tag, np.round(P, 3), fl, ok, len(hits)))


for mode in ("closeup", "lookat"):
    print("\n=== %s  half=0.30  aim=cnt_lid+TraySlot ===" % mode)
    for nm in ["global_pipette_camera", "global_centrifuge_camera"]:
        cp = "/World/TaskArea/Helpers/Cameras/Global/" + nm
        hits = [str(p.GetPath()) for p in st.Traverse()
                if any(s in str(p.GetPath()) for s in ("cnt_lid", "TraySlot"))]
        pts = [world(h) for h in hits]
        cen = [float(np.mean([q[i] for q in pts])) for i in range(3)]
        restore()
        ARGS.cam_closeup, ARGS.cam_lookat = (0.30, 0.0) if mode == "closeup" else (0.0, 0.30)
        if mode == "closeup":
            NS["_closeup"](None, st, cp, hits[0], cen)
        else:
            NS["_lookat"](None, st, cp, hits[0], 0.30, cen)
        print("  -- %s" % nm)
        report(cp, hits, mode)
