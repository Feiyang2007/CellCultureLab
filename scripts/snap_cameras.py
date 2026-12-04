"""把场景里每个相机各出一帧 PNG，并把"会被搬的物体"投影标在画面上。

为什么要单独跑（2026-12-01 本机）：
    汇报要真素材，而 --cam-follow 出片得先知道哪个 global_* 相机框得住要做动作的
    那批物体。运行期 UsdGeom.Camera.Define 出来的新相机在 5.1 里渲成整帧纯黑
    （render product 建了但拿不到场景光照），所以机位只能从 USD 现成相机里挑。

跑法（本机，一次只开一个 Isaac 实例）：
    D:/IsaacSim5/env/Scripts/python.exe -u scripts/snap_cameras.py
"""
import os
import sys
import time

from isaacsim import SimulationApp

RES = (640, 480)
app = SimulationApp({"headless": True, "width": RES[0], "height": RES[1]})

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")
OUT = os.path.join(PROJ, "docs", "汇报_20261201", "figs")

# 演示三条片子实际会搬/开的东西，挑机位就是看它们在不在框里
INTEREST = ("Tube50mL", "Plate96Well", "Tube15mL", "Tube2mL", "Centrifuge5430",
            "Counter", "FlaskRP1000ml", "Tip")


def main():
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    ctx = omni.usd.get_context()
    if not ctx.open_stage(SCENE):
        print("打不开场景", SCENE)
        app.close()
        return 2
    stage = ctx.get_stage()
    cams = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
    print("场景相机 %d 个：%s" % (len(cams), ",".join(c.rsplit("/", 1)[-1] for c in cams)))

    obj_paths = []
    for name in INTEREST:
        hit = [str(p.GetPath()) for p in stage.Traverse()
               if str(p.GetPath()).rsplit("/", 1)[-1].startswith(name)]
        if hit:
            obj_paths.append(hit[0])

    tl = omni.timeline.get_timeline_interface()
    tl.play()
    for _ in range(24):
        app.update()
    physx = omni.physx.get_physx_interface()

    def pos_of(path):
        try:
            ret = physx.get_rigidbody_transformation(path)
        except Exception:
            return None
        if isinstance(ret, dict) and ret.get("position") is not None:
            return np.array([float(v) for v in ret["position"]])
        prim = stage.GetPrimAtPath(path)
        if not prim:
            return None
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = m.ExtractTranslation()
        return np.array([float(t[0]), float(t[1]), float(t[2])])

    rc = 0
    for path in cams:
        short = path.rsplit("/", 1)[-1]
        if "wrist" in short:
            print("跳过 %s（挂机器人 payload，离线资产不一定拉得到）" % short)
            continue
        cam = Camera(prim_path=path, name="snap", resolution=RES)
        try:
            cam.initialize()
        except Exception as exc:
            print("%s initialize 失败：%s %s" % (short, type(exc).__name__, exc))
            rc = 3
            continue
        for _ in range(10):
            app.update()
        frame = np.asarray(cam.get_rgba())[:, :, :3]
        h, w = frame.shape[:2]
        mean = float(np.mean(frame))
        img = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR)
        cprim = stage.GetPrimAtPath(path)
        # pxr 里没有 Camera.GetCameraTransform，也没有 GetAttribute（这版 schema 不接
        # Usd.ModelAPI 的那套）；机位从 Xformable 的世界矩阵求逆拿，参数从 prim 读。
        m = UsdGeom.Xformable(cprim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        view = m.GetInverse()
        fl = float(cprim.GetAttribute("focalLength").Get() or 18.1475)
        apw = float(cprim.GetAttribute("horizontalApertureSize").Get() or 36.0)
        aph = float(cprim.GetAttribute("verticalApertureSize").Get() or apw * h / w)
        hits = []
        for op in obj_paths:
            p = pos_of(op)
            if p is None:
                continue
            v = view.Transform(Gf.Vec3d(*[float(x) for x in p]))
            if v[2] > -0.05:
                continue  # 在相机背后
            u = w * 0.5 + (v[0] / -v[2]) * (fl / apw) * w
            yy = h * 0.5 - (v[1] / -v[2]) * (fl / aph) * h
            if 0 <= u < w and 0 <= yy < h:
                nm = op.rsplit("/", 1)[-1]
                hits.append(nm)
                cv2.drawMarker(img, (int(u), int(yy)), (0, 255, 255),
                               cv2.MARKER_CROSS, 22, 2)
                cv2.putText(img, nm, (int(u) + 12, int(yy) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        dst = os.path.join(OUT, "cam_%s.png" % short)
        cv2.imwrite(dst, img)
        print("%-26s %dx%d mean=%5.1f 框内 %d 个：%s" % (
            short, w, h, mean, len(hits), ",".join(h[:20] for h in hits[:6])))
        if mean < 2.0:
            rc = rc or 4
    tl.stop()
    print("输出：%s   耗时 %.0fs" % (OUT, time.time() - t_all))
    app.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
