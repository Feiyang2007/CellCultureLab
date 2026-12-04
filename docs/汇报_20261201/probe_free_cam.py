"""CPU：给计数仪找一个能拍到的机位。
作者三台相机全都框不住计数仪（cnt_lid 投到 u=−656，画面外 656 px），
所以只能自己写机位+朝向。约束：机位不能落在任何碰撞体的世界盒里，
且仓盖/样品托/关盖后的盖面都要投影进框并留边距。"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "scripts"))
import _pxr_env; _pxr_env.bootstrap()
from pxr import Usd, UsdGeom, UsdPhysics, Gf
PJ = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
st = Usd.Stage.Open(os.path.join(PJ, "assets", "scenes", "biolab_main_v09.usda"))
W, H, FL, APW = 1200, 800, 18.1475, 20.955
APH = APW * H / W
MARGIN = 0.06          # 画面边距留 6%，别贴边
TARGET = np.array([-0.78, -0.05, 1.15])   # cnt_lid 与 TraySlot 的质心

# 1) 收集所有带碰撞的 prim 的世界盒
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
boxes = []
for p in st.Traverse():
    if not p.HasAPI(UsdPhysics.CollisionAPI):
        continue
    r = cache.ComputeWorldBound(p).ComputeAlignedRange()
    if r.IsEmpty():
        continue
    lo = np.array([r.min[i] for i in range(3)]); hi = np.array([r.max[i] for i in range(3)])
    if (hi - lo).max() > 3.0:      # 地面/整层楼板那种巨型盒，不算遮挡
        continue
    boxes.append((str(p.GetPath()), lo, hi))
print("碰撞体世界盒：%d 个" % len(boxes))


def blocked(pt, pad=0.02):
    for path, lo, hi in boxes:
        if np.all(lo - pad <= pt) and np.all(pt <= hi + pad):
            return path, lo, hi
    return None


# 2) 由「相机看向 TARGET」反解 rotateYXZ 三元组（槽位顺序已实测为 X,Y,Z）
def euler_to_look(cam, tgt):
    z = (cam - tgt) / np.linalg.norm(cam - tgt)      # 相机本地 +Z = 背离目标
    tmp = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.98 else np.array([1.0, 0.0, 0.0])
    x = np.cross(tmp, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    C = np.vstack([x, y, z]).T                        # 列=本地轴在世界系
    bx = np.arcsin(np.clip(C[2][1], -1, 1)); cb = np.cos(bx)
    by = np.arctan2(-C[2][0] / cb, C[2][2] / cb)
    bz = np.arctan2(-C[0][1] / cb, C[1][1] / cb)
    return np.degrees([bx, by, bz]), np.vstack([x, y, z])


def project(axes, cam, p):
    """axes: 行=本地 X/Y/Z 在世界系。USD 相机看向 -Z。"""
    d = np.array(p, float) - cam
    q = axes @ d
    z = -q[2]
    if z <= 1e-3:
        return None
    u = (q[0] * FL / APW) / z + 0.5
    v = (q[1] * FL / APH) / z + 0.5
    return np.array([u * W, (1 - v) * H, z])


# 3) 在 TARGET 周围半球上扫半径/方位/仰角
AIMS = {"cnt_lid": [-0.78, -0.025, 1.197], "TraySlot": [-0.78, -0.08, 1.093],
        "盖面顶": [-0.78, -0.05, 1.30], "管起点": [-1.6512, -1.7603, 0.8719]}
cands = []
for dist in [0.45, 0.55, 0.7, 0.9, 1.1]:
    for ele in [12, 25, 40, 55, 70]:
        for azi in range(0, 360, 15):
            e, a = np.radians(ele), np.radians(azi)
            off = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            cam = TARGET + off * dist
            if cam[2] < 0.95 or cam[2] > 2.2:
                continue
            if abs(cam[0]) > 4 or abs(cam[1]) > 4:
                continue
            b = blocked(cam)
            if b:
                continue
            deg, axes = euler_to_look(cam, TARGET)
            pxs = {k: project(axes, cam, v) for k, v in AIMS.items()}
            if pxs["cnt_lid"] is None or pxs["TraySlot"] is None:
                continue
            inside = [k for k, v in pxs.items() if v is not None and
                      W * MARGIN <= v[0] <= W * (1 - MARGIN) and H * MARGIN <= v[1] <= H * (1 - MARGIN)]
            half = dist * APW / FL          # 画面宽（米）
            score = (len(inside), -abs(half - 0.45), -dist)
            cands.append((score, dist, ele, azi, cam, deg, half, inside, pxs))
cands.sort(key=lambda t: t[0], reverse=True)
print("\n候选机位（按 在框目标数 / 画面宽≈0.45m / 距离）：")
for s, dist, ele, azi, cam, deg, half, inside, pxs in cands[:6]:
    print("  距 %.2f m 仰 %2d° 方位 %3d°  机位 %s  画面宽 %.2f m  在框 %s"
          % (dist, ele, azi, np.round(cam, 3), half, inside))
    print("      朝向写 (%.1f, %.1f, %.1f)°  px: %s" % (
        deg[0], deg[1], deg[2], {k: None if v is None else np.round(v[:2], 0).tolist() for k, v in pxs.items()}))
if not cands:
    print("  全部被挡，没有可用机位")
