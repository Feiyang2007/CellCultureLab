"""CPU：给计数仪仓盖找机位，第二版。
第一版只查「机位不在碰撞体盒内」，结果相机站在计数仪侧面看一块白板——
仓盖被仪器自己的机身挡住了。这版加两条：
  1) 视线遮挡检测：相机→仓盖中心的线段不能穿过任何别的碰撞体盒；
  2) 仓盖在画面里要真的占地方（按 lid_plate 的包围盒投影算占比）。
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "scripts"))
import _pxr_env; _pxr_env.bootstrap()
from pxr import Usd, UsdGeom, UsdPhysics
PJ = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
st = Usd.Stage.Open(os.path.join(PJ, "assets", "scenes", "biolab_main_v09.usda"))
W, H, FL, APW = 1200, 800, 18.1475, 20.955
APH = APW * H / W
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)

boxes, lid_box = [], None
for p in st.Traverse():
    if not p.HasAPI(UsdPhysics.CollisionAPI):
        continue
    r = cache.ComputeWorldBound(p).ComputeAlignedRange()
    if r.IsEmpty():
        continue
    lo = np.array([r.min[i] for i in range(3)]); hi = np.array([r.max[i] for i in range(3)])
    if (hi - lo).max() > 3.0:
        continue
    pp = str(p.GetPath())
    if pp.startswith("/World/TaskArea/Stations/AClass/CellCounter/cnt_lid"):
        lid_box = (lo, hi)
    else:
        boxes.append((pp, lo, hi))
print("仓盖碰撞盒 %s；其它碰撞体 %d 个" % (str(lid_box[0].round(3)) + " ~ " + str(lid_box[1].round(3)), len(boxes)))
LID = (lid_box[0] + lid_box[1]) / 2.0
print("仓盖中心 %s" % np.round(LID, 3))


def slab(o, d, lo, hi, pad=0.005):
    """线段 o+t*d (t in [0,1]) 与 AABB 相交？"""
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-9:
            if o[i] < lo[i] - pad or o[i] > hi[i] + pad:
                return False
            continue
        a, b = (lo[i] - pad - o[i]) / d[i], (hi[i] + pad - o[i]) / d[i]
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return False
    return True


def occluded(cam, tgt):
    d = tgt - cam
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return "重合"
    d = d / L
    for pp, lo, hi in boxes:
        if slab(cam, d, lo, hi) and np.linalg.norm(((lo + hi) / 2 - cam)) < L + 0.3:
            return pp
    return None


def basis(cam, tgt):
    z = (cam - tgt) / np.linalg.norm(cam - tgt)
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def frac_in_frame(axes, cam, lo, hi, n=3):
    """把盒子的 n^3 个采样点投影，算落在画面内的比例 + 像素跨度。"""
    us, vs, cnt = [], [], 0
    rng = np.linspace(0, 1, n)
    for a in rng:
        for b in rng:
            for c in rng:
                p = lo + (hi - lo) * np.array([a, b, c])
                q = axes @ (p - cam)
                z = -q[2]
                if z <= 1e-3:
                    continue
                u = (q[0] * FL / APW) / z + 0.5
                v = (q[1] * FL / APH) / z + 0.5
                if 0 <= u <= 1 and 0 <= v <= 1:
                    cnt += 1
                us.append(u * W); vs.append((1 - v) * H)
    if not us:
        return 0.0, 0.0
    span = max(max(us) - min(us), max(vs) - min(vs))
    return cnt / float(n ** 3), span


res = []
for dist in [0.45, 0.55, 0.7, 0.9]:
    for ele in [15, 30, 45, 60, 75]:
        for azi in range(0, 360, 15):
            e, a = np.radians(ele), np.radians(azi)
            cam = LID + np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]) * dist
            if not (0.95 <= cam[2] <= 2.3) or abs(cam[0]) > 4 or abs(cam[1]) > 4:
                continue
            if occluded(cam, LID):
                continue
            axes = basis(cam, LID)
            fr, span = frac_in_frame(axes, *[(cam, None)][0][:2], lid_box[0], lid_box[1]) \
                if False else frac_in_frame(axes, cam, lid_box[0], lid_box[1])
            if fr < 0.85 or span < 200:
                continue
            deg = np.degrees(np.array([np.arcsin(np.clip((axes.T)[2][1], -1, 1)),
                                        0.0, 0.0]))
            res.append((span, dist, ele, azi, cam, fr))
res.sort(reverse=True)
print("\n可用机位（仓盖不被挡 + 占画面 ≥200 px），按仓盖像素跨度排序：")
for span, dist, ele, azi, cam, fr in res[:8]:
    print("  仓盖跨度 %5.0f px  距 %.2f m 仰 %2d° 方位 %3d°  机位 %s  在框采样 %.0f%%"
          % (span, dist, ele, azi, np.round(cam, 3), fr * 100))
print("\n共 %d 个候选" % len(res))
