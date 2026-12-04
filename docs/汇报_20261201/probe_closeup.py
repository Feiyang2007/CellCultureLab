"""离线验特写机位（CPU，不起 Isaac）：按 _closeup 的同一套算法，
把物体和它 ±20 cm 的方框投到 1200x800 画面上，看放大后到底占多少像素、
会不会出框。上一轮白花 10 分钟就是没先算这一步。
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import _pxr_env  # noqa: E402

_pxr_env.bootstrap()
from pxr import Usd, UsdGeom  # noqa: E402
import numpy as np  # noqa: E402

AIM = ""
PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
W, H = 1200, 800


def task_prims(t):
    out, seen = [], set()

    def walk(x):
        if isinstance(x, str):
            if x.startswith("/World/") and x not in seen:
                seen.add(x)
                out.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(t)
    return out


def world_xyz(stage, path):
    pr = stage.GetPrimAtPath(path)
    if not pr:
        return None
    m = UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = m.ExtractTranslation()
    return np.array([float(t[0]), float(t[1]), float(t[2])]), m


def main(ids, half, cam_sub, aim=""):
    stage = Usd.Stage.Open(os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda"))
    tj = json.load(open(os.path.join(PROJ, "outputs", "task_suite", "tasks_v01.4_seed0.json"),
                        encoding="utf8"))
    tasks = tj["tasks"] if isinstance(tj, dict) else tj
    cams = []
    for pr in stage.Traverse():
        if pr.IsA(UsdGeom.Camera) and cam_sub in str(pr.GetPath()):
            r = world_xyz(stage, str(pr.GetPath()))
            fl = float(pr.GetAttribute("focalLength").Get() or 18.1475)
            apw = float(pr.GetAttribute("horizontalAperture").Get() or 20.955)
            aph = float(pr.GetAttribute("verticalAperture").Get() or apw * 0.73)
            cams.append((str(pr.GetPath()), r[0], r[1], fl, apw, aph))
    print("候选相机：%s" % ",".join(c[0].rsplit("/", 1)[-1] for c in cams))
    for t in tasks:
        tid = t.get("id")
        if tid not in ids:
            continue
        watch = task_prims(t)
        cand = ([q for q in watch if aim in q] if aim
                else [q for q in watch if "/Objects/" in q] or watch[:1])
        if not cand:
            print("%s: watch 空（%s）" % (tid, watch[:4]))
            continue
        tgt = cand[0]
        rw = world_xyz(stage, tgt)
        if not rw:
            print("%s: 目标 %s 不在场景里" % (tid, tgt))
            continue
        tw = rw[0]
        best = None
        for cp, cw, cm, _fl0, apw, aph in cams:
            A = np.array([[cm.GetRow3(i)[j] for j in range(3)] for i in range(3)], float)
            d = tw - cw
            v = d @ A[:2].T
            ncw = cw + v[0] * A[0] + v[1] * A[1]          # 挪到光轴上
            dist = float(np.linalg.norm(tw - ncw))
            fl = dist * apw / (2.0 * half)
            ppm = (0.5 * W) / half                        # 每米多少像素
            score = (dist,)
            if best is None or score < best[0]:
                best = (score, cp, ncw, fl, dist, ppm)
        (_, cp, ncw, fl, dist, ppm) = best
        A = None
        fl_home = None
        for c0, cw0, cm0, f0, _a, _b in cams:
            if c0 == cp:
                A = np.array([[cm0.GetRow3(i)[j] for j in range(3)] for i in range(3)], float)
                fl_home = f0
        # 物体挪动 ±half 时还剩多少像素
        offs = {"起点": tw}
        g = (t.get("goal") or {})
        if g.get("target_xyz"):
            offs["落点"] = np.array([float(x) for x in g["target_xyz"]])
        print("\n%s  目标=%s  机位=%s" % (tid, tgt.rsplit("/", 1)[-1], cp.rsplit("/", 1)[-1]))
        print("   距离 %.2f m，焦距写 %.2f（作者值 %.2f），画面半幅 %.2f m，%.0f px/米"
              % (dist, fl, fl_home, half, ppm))
        for k, p in offs.items():
            c = A @ (p - ncw)
            ux, uy = c[0] / (2.0 * half), c[1] / (2.0 * half * H / W)
            px, py = W * (0.5 + ux), H * (0.5 - uy)
            print("   %s 投到像素 (%.0f, %.0f)  %s" % (k, px, py,
                  "在框内" if 0 <= px < W and 0 <= py < H else "!! 出框"))
        tube_h = 0.10
        print("   10 cm 的管子 → %.0f px 高；挪 6 cm → %.0f px 位移"
              % (tube_h * ppm, 0.06 * ppm))


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["spatial_02", "object_02"],
         float(sys.argv[2]) if len(sys.argv) > 2 else 0.20,
         sys.argv[3] if len(sys.argv) > 3 else "Cameras",
         sys.argv[4] if len(sys.argv) > 4 else "")
