"""CPU：long_horizon_00 的目标（计数仪仓盖 cnt_lid、样品托 TraySlot、1.5 mL 管）
到底被哪台作者相机看得见？上一轮我硬指定 global_pipette，结果相机被横移推进了几何体里。
同时把候选特写机位做「是否落在某个 prim 包围盒内」的体检。"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "scripts"))
import _pxr_env; _pxr_env.bootstrap()
from pxr import Usd, UsdGeom, Gf
PJ = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
st = Usd.Stage.Open(os.path.join(PJ, "assets", "scenes", "biolab_main_v09.usda"))
W, H = 1200, 800
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)

AIMS = ["cnt_lid", "TraySlot", "Tube_R", "cnt_body"]
aims = []
for pat in AIMS:
    for p in st.Traverse():
        pp = str(p.GetPath())
        if pat in pp and "/visuals/" not in pp and p.IsA(UsdGeom.Xform):
            m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = m.ExtractTranslation()
            aims.append((pp, np.array([float(t[i]) for i in range(3)])))
            break
print("目标点位：")
for pp, t in aims:
    print("   %-58s %s" % (pp, np.round(t, 3)))
cen = np.mean([t for _, t in aims], axis=0)
print("   质心 %s" % np.round(cen, 3))


def project(cam_path, pts):
    prim = st.GetPrimAtPath(cam_path)
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    mi = m.GetInverse()
    cam = np.array([float(m.ExtractTranslation()[i]) for i in range(3)])
    fl = float(prim.GetAttribute("focalLength").Get())
    apw = float(prim.GetAttribute("horizontalAperture").Get())
    aph = float(prim.GetAttribute("verticalAperture").Get())
    # 作者 aperture 与 1200x800 的宽高比不一致时，Isaac 会把 verticalAperture 改成方像素值
    aph = apw * H / W
    out = []
    for p in pts:
        q = Gf.Transform(mi).TransformPoint(Gf.Vec3d(*[float(v) for v in p]))
        z = -float(q[2])
        if z <= 1e-3:
            out.append(None); continue
        u = (float(q[0]) * fl / apw) / z + 0.5
        v = (float(q[1]) * fl / aph) / z + 0.5
        out.append((u * W, (1 - v) * H, z))
    return cam, fl, out


for name in ["global_pipette_camera", "global_tube_camera", "global_centrifuge_camera"]:
    path = "/World/TaskArea/Helpers/Cameras/Global/" + name
    cam, fl, pr = project(path, [t for _, t in aims])
    ok = [x for x in pr if x and 0 <= x[0] < W and 0 <= x[1] < H]
    print("\n%s  机位 %s fl=%.2f  在框内 %d/%d" % (name, np.round(cam, 3), fl, len(ok), len(pr)))
    for (pp, t), x in zip(aims, pr):
        print("   %-50s %s" % (pp.split("/")[-1],
              "背后" if x is None else "px (%6.0f,%6.0f) 距离 %.2f m %s" %
              (x[0], x[1], x[2], "✓" if 0 <= x[0] < W and 0 <= x[1] < H else "✗")))


def contained(pt):
    p = np.array(pt, float)
    hits = []
    for pr_ in st.Traverse():
        if not pr_.IsA(UsdGeom.Xform):
            continue
        r = cache.ComputeWorldBound(pr_).ComputeAlignedRange()
        if not r.IsEmpty():
            lo = np.array([r.min[i] for i in range(3)]); hi = np.array([r.max[i] for i in range(3)])
            if np.all(lo <= p) and np.all(p <= hi):
                e = hi - lo
                if not any(q != str(pr_.GetPath()) and np.all((np.array([cache.ComputeWorldBound(
                        st.GetPrimAtPath(q)).ComputeAlignedRange().max[i] -
                        cache.ComputeWorldBound(st.GetPrimAtPath(q)).ComputeAlignedRange().min[i]
                        for i in range(3)]) <= e)) for q, _ in hits):
                    hits.append((str(pr_.GetPath()), e))
    return hits


print("\n候选特写机位体检（半幅 0.30 m → 画面宽 0.60 m）：")
for name in ["global_pipette_camera", "global_tube_camera", "global_centrifuge_camera"]:
    path = "/World/TaskArea/Helpers/Cameras/Global/" + name
    cam, fl, _ = project(path, [cen])
    axes = np.array([[float(UsdGeom.Xformable(st.GetPrimAtPath(path))
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetRow3(i)[j]) for j in range(3)]
        for i in range(3)])
    d = cen - cam
    v = d @ axes[:2].T
    new = cam + v[0] * axes[0] + v[1] * axes[1]
    dist = float(np.linalg.norm(new - cen))
    half = 0.30
    _, _, pr2 = project(path, [new])  # 只为拿 fl
    print("   %-28s 横移后机位 %s 距目标 %.2f m" % (name, np.round(new, 3), dist))
    h = contained(new)
    print("        %s" % ("不在任何几何体内 ✓" if not h else
          "落在几何体内 ✗ " + ", ".join("%s 盒 %s" % (a, np.round(b, 2)) for a, b in h)))
