"""CPU：验 look-at 机位（沿「作者机位→目标」这条已知无遮挡的射线推到指定距离，
再把相机转向目标），确认目标落在画面正中、以及 lid/tray 的像素跨度。
约定已实测：A(基行) = (Rz@Rx@Ry)^T。"""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "scripts"))
import _pxr_env; _pxr_env.bootstrap()
from pxr import Usd, UsdGeom, Gf
import numpy as np
PJ = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
W, H = 1200, 800
st = Usd.Stage.Open(os.path.join(PJ, "assets", "scenes", "biolab_main_v09.usda"))
FL, APW, APH = 18.1475, 20.955, 15.29


def lookat(euler_yxz, campos, tgt):
    z = campos - tgt
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(z, up))) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    B = np.vstack([x, y, z])          # 行=相机轴在世界里
    C = B.T                           # 需要 C = Rz@Rx@Ry
    b = np.arcsin(max(-1.0, min(1.0, C[2][1])))
    cb = np.cos(b)
    if abs(cb) < 1e-6:
        c, a = 0.0, np.arctan2(-C[1][0], C[0][0])
    else:
        c = np.arctan2(-C[2][0] / cb, C[2][2] / cb)
        a = np.arctan2(-C[0][1] / cb, C[1][1] / cb)
    e = np.degrees([b, c, a])   # 实测槽位是 (X, Y, Z)，不是名字里的 YXZ
    euler_yxz.Set(Gf.Vec3f(*[float(v) for v in e]))
    return e


def world(p):
    pr = st.GetPrimAtPath(p)
    if not pr: return None
    m = UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array([float(m.ExtractTranslation()[i]) for i in range(3)])


def bbox(p):
    pr = st.GetPrimAtPath(p)
    if not pr: return None
    b = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    r = b.ComputeWorldBound(pr).ComputeAlignedRange()
    return np.array([[r.min[i], r.max[i]] for i in range(3)])


def main(cam_name, tgt_sub, half):
    cam_path = "/World/TaskArea/Helpers/Cameras/Global/" + cam_name
    cam = st.GetPrimAtPath(cam_path)
    ops = {o.GetOpName(): o for o in UsdGeom.Xformable(cam).GetOrderedXformOps()}
    tr, eu = ops["xformOp:translate"], ops["xformOp:rotateYXZ"]
    p0 = np.array([float(v) for v in tr.Get()])
    hits = [p for p in ["/World/TaskArea/Stations/CellCounter"] if st.GetPrimAtPath(p)]
    tgt_path = [p for p in hits if tgt_sub in p][0] if hits else None
    if not tgt_path:
        for p in [str(x.GetPath()) for x in st.Traverse() if tgt_sub in str(x.GetPath())]:
            if "/World/" in p and (tgt_path is None or p.count("/") < tgt_path.count("/")):
                tgt_path = p
    T = world(tgt_path)
    dist = half / (0.5 * APW / FL)
    campos = T + (p0 - T) / np.linalg.norm(p0 - T) * dist
    tr.Set(Gf.Vec3d(*[float(v) for v in campos]))
    e = lookat(eu, campos, T)
    M = UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    A = np.array([[M.GetRow3(i)[j] for j in range(3)] for i in range(3)], float)
    got = np.array([M.ExtractTranslation()[i] for i in range(3)], float)
    d = A @ (T - got); depth = -d[2]
    px, py = W * (0.5 + d[0] / depth * FL / APW), H * (0.5 - d[1] / depth * FL / APH)
    print("目标 %s\n  写入机位 %s 读回 %s（差 %.1e）" % (tgt_path, np.round(campos, 3), np.round(got, 3), np.abs(campos - got).max()))
    print("  euler 槽位(X,Y,Z) 写 %s，depth %.3f m，目标投到 (%.0f, %.0f) 期望 (600,400)" % (np.round(e, 2), depth, px, py))
    print("  画面半幅 %.2f m → %.0f px/米" % (half, 0.5 * W / half))
    for sub in ["cnt_lid", "TraySlot", "Tube"]:
        hit = [str(x.GetPath()) for x in st.Traverse() if sub in str(x.GetPath()) and "/World/" in str(x.GetPath())]
        if not hit:
            print("   %s 没找到" % sub); continue
        p2 = hit[0]
        bb = bbox(p2)
        if bb is None: continue
        uv = []
        for k in (0, 1):
            q = np.array([bb[0][k], bb[1][k], bb[2][k]])
            dd = A @ (q - got)
            if dd[2] > -0.01: continue
            uv.append((W * (0.5 + dd[0] / -dd[2] * FL / APW), H * (0.5 - dd[1] / -dd[2] * FL / APH)))
        if uv:
            xs = [u for u, v in uv]; ys = [v for u, v in uv]
            print("   %-9s %-40s px x[%.0f,%.0f] y[%.0f,%.0f] %s"
                  % (sub, p2.rsplit("/", 1)[-1], min(xs), max(xs), min(ys), max(ys),
                     "全在框内" if min(xs) > 0 and max(xs) < W and min(ys) > 0 and max(ys) < H else "部分出框"))
        else:
            print("   %-9s %-40s 在相机背后" % (sub, p2.rsplit("/", 1)[-1]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "global_pipette_camera",
         sys.argv[2] if len(sys.argv) > 2 else "cnt_lid",
         float(sys.argv[3]) if len(sys.argv) > 3 else 0.30)
