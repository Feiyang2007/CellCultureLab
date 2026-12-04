"""CPU：给定一个候选机位，列出「机位落在它包围盒里」的 prim。
上一轮 look-at 渲染出来是空台面，最可能就是相机被塞进了某个几何体内部。"""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "scripts"))
import _pxr_env; _pxr_env.bootstrap()
from pxr import Usd, UsdGeom
import numpy as np
PJ = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
st = Usd.Stage.Open(os.path.join(PJ, "assets", "scenes", "biolab_main_v09.usda"))
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
                          useExtentsHint=False)


def inside(pt, margin=0.0):
    p = np.array(pt, float)
    hits = []
    for pr in st.Traverse():
        if not pr.IsA(UsdGeom.Xform):
            continue
        r = cache.ComputeWorldBound(pr).ComputeAlignedRange()
        if not r.IsEmpty():
            lo, hi = np.array([r.min[i] for i in range(3)]), np.array([r.max[i] for i in range(3)])
            if np.all(lo - margin <= p) and np.all(p <= hi + margin):
                hits.append((str(pr.GetPath()), hi - lo))
    return p, hits


def shrink(hits):
    """父盒必然套住子盒，只留最小的那些才说明问题。"""
    out = []
    for p, e in hits:
        if not any(q != p and np.all(e2 <= e) for q, e2 in hits):
            out.append((p, e))
    return out


for name, pt in [("look-at 机位(pipette→cnt_lid+TraySlot 质心)", [-1.258, -0.195, 1.262]),
                 ("close-up 机位(pipette 横移)", [-1.456, 0.43, 1.609]),
                 ("作者 pipette 机位", [-2.111, -0.393, 1.569])]:
    p, hits = inside(pt)
    print("\n%s = %s" % (name, np.round(p, 3)))
    if not hits:
        print("   不在任何 prim 盒内")
    for q, e in sorted(shrink(hits), key=lambda t: t[1].sum())[:8]:
        print("   在盒内：%s  盒尺寸 %s" % (q, np.round(e, 3)))
