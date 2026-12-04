# -*- coding: utf-8 -*-
"""预烘焙抓取场景：停用全部指部凸包 + 官方 Robotiq CAD 指片/胶垫替换视觉。

s3 资产路径只有 Kit 进程内的解析器能打开，故先启 headless app（不 play），
再用纯 pxr 编辑并写根层：
  python make_grasp_scene.py <src.usda> <dst.usda>
改动：
  1) 关闭所有实例化（SetInstanceable(False)）；
  2) 8 个指部 body（inner/outer_finger, inner/outer_knuckle）× 2 爪，
     其下全部 Mesh 碰撞 collisionEnabled=False；
  3) 每个 inner_finger 下补 PadBox 平盒垫（CollisionAPI，物理接触面）
     + 官方 CAD 指片/胶垫（robotiq_opensource，挂载矩阵见 _cad_mounts.json，
     垫面与 PadBox 接触面重合）——PadBox 仅物理，渲染由 CAD 件承担；
  4) 掌部反冲挡墙（只碰撞不渲染）。
"""
import json
import os
import sys

import numpy as np

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf

FINGER_KEYS = ("inner_finger", "outer_finger", "inner_knuckle", "outer_knuckle")

# 指垫：平盒垫（长方体网格）。盒中心/朝向沿用圆柱行（g17 已验证配方，
# 物理零改动）：e0/e1 = 原半径方向（u、z），e2 = 原轴方向（w），
# 半尺寸 (8,8,15)mm，面位置与旧圆柱最凸点完全重合。
PAD_ROWS = {
    "left_inner_finger": (
        (0.0004832, 0.0079144, 0.0010625),
        (-0.0032724, 0.0011672, -0.0072062),
        (-0.0273153, 0.0000024, 0.0124044),
        (0.024180, -0.028718, 0.210454, 1.0),
    ),
    "right_inner_finger": (
        (0.0004832, 0.0079140, 0.0010654),
        (-0.0032724, 0.0011698, -0.0072058),
        (-0.0273153, -0.0000021, 0.0124044),
        (0.020617, -0.034901, 0.202597, 1.0),
    ),
}


# 掌部反冲挡墙：椭圆竖板（u 向 r7 / w 向 r1.2 / h36mm）。必须完全避开垫子扫掠
# 体积（垫尾缘最小 cw 53.4）——旧挡墙在扫掠区内与垫后角相磨，把管崩飞/掀翻。
# 面 cw 52.9，管后滑 ≤5.5mm 触墙；板顶 0.915（降后）全高防倾倒。
# 行 = [r_u·R7ᵀu; r_w·R7ᵀw; h·R7ᵀẑ] + t（t=R7ᵀ·(c−p7)）
PALM_WALL_X = (
    (0.005894, 0.0036295, 0.00104475),
    (-0.00039869, 0.000336, 0.00108091),
    (0.01531044, -0.02908548, 0.01468548),
    (-0.1059990, 0.1751459, -0.0297473, 1.0),
)

def _box_rows(rows):
    out = []
    for row in rows[:3]:
        m = (row[0] ** 2 + row[1] ** 2 + row[2] ** 2) ** 0.5
        out.append((row[0] / m, row[1] / m, row[2] / m))
    out.append(tuple(rows[3][:3]))
    return out


HERE = os.path.dirname(os.path.abspath(__file__))
_par = lambda n: np.load(os.path.join(HERE, "..", "assets", "robotiq_opensource",
                                      "parts", n))
CAD_FINGER = _par("inner_finger.npz")
CAD_PAD = _par("pad.npz")
CAD_OUTER = _par("outer_finger.npz")
CAD_MOUNTS = json.load(open(os.path.join(HERE, "_cad_mounts.json")))["mounts"]


def _add_cad_mesh(stage, path, npz, F, mat):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set([Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
                              for v in npz["v"]])
    mesh.GetFaceVertexCountsAttr().Set([len(f) for f in npz["f"]])
    mesh.GetFaceVertexIndicesAttr().Set([int(i) for f in npz["f"] for i in f])
    mesh.GetSubdivisionSchemeAttr().Set("none")
    mesh.GetDoubleSidedAttr().Set(True)
    xf = UsdGeom.Xformable(mesh.GetPrim())
    # F 是列向量约定（np: [R|t; 0 1]），Gf.Matrix4d(*flat) 期望行向量约定
    # （p' = p·M，平移在最后一行）→ 先转置再铺平，否则旋转被倒置且平移丢失。
    xf.AddTransformOp().Set(Gf.Matrix4d(
        *[float(v) for v in np.asarray(F, dtype=np.float64).T.ravel()]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(mat)
    return mesh


def main(src, dst):
    stage = Usd.Stage.Open(src)
    inst = [p.GetPath() for p in stage.Traverse() if p.IsInstance()]
    print("instances:", len(inst))
    for r in inst:
        stage.GetPrimAtPath(r).SetInstanceable(False)

    # 吸头场景本只留 Tip_B04（35 个邻位已在 overlay 停用），无邻盖碰撞走廊问题，
    # 无需抬升目标吸头；此前的 +8mm 升垫因该 prim xform 为 matrix op 从未生效。

    made = []

    mat = UsdShade.Material.Define(stage, "/World/Looks/PadRubber")
    mp = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mp.CreateStaticFrictionAttr(1.5)
    mp.CreateDynamicFrictionAttr(1.5)
    mp.CreateRestitutionAttr(0.0)

    # 白垫材质：物理摩擦与 PadRubber 相同，仅颜色白，和指面同色 → 垫即所见。
    matw = UsdShade.Material.Define(stage, "/World/Looks/PadWhite")
    mpw = UsdPhysics.MaterialAPI.Apply(matw.GetPrim())
    mpw.CreateStaticFrictionAttr(1.5)
    mpw.CreateDynamicFrictionAttr(1.5)
    mpw.CreateRestitutionAttr(0.0)
    shw = UsdShade.Shader.Define(stage, "/World/Looks/PadWhite/Shader")
    shw.CreateIdAttr("UsdPreviewSurface")
    shw.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.92, 0.92, 0.92))
    shw.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    matw.CreateSurfaceOutput().ConnectToSource(shw.ConnectableAPI(), "surface")

    # 官方 CAD 指片材质（深灰金属，Robotiq 原色 0.1）
    matf = UsdShade.Material.Define(stage, "/World/Looks/CADFinger")
    shf = UsdShade.Shader.Define(stage, "/World/Looks/CADFinger/Shader")
    shf.CreateIdAttr("UsdPreviewSurface")
    shf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.10, 0.10, 0.10))
    shf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    matf.CreateSurfaceOutput().ConnectToSource(shf.ConnectableAPI(), "surface")

    pad_jobs = []
    for p in stage.Traverse():
        nm = p.GetName().lower()
        if not any(k in nm for k in FINGER_KEYS):
            continue
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        disabled = 0
        padmesh = None
        is_inner = "inner_finger" in nm
        for ch in Usd.PrimRange(p):
            if ch.GetPrimTypeInfo().GetTypeName() != "Mesh":
                continue
            if ch.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(ch).GetCollisionEnabledAttr().Set(False)
                disabled += 1
            # 旧白色指垫视觉与物理连杆反相（闭爪时反而张开），只会造成剪刀感/
            # 错位，包裹感由白 PadBox 承担 → 只藏这组叶片渲染（碰撞本已禁用）。
            nmc = ch.GetName().lower()
            if is_inner and ("finger4step" in nmc or "fingertipsstep" in nmc):
                UsdGeom.Imageable(ch).GetVisibilityAttr().Set("invisible")
            if "finger4step" in nmc and padmesh is None:
                padmesh = ch
        rel = "/".join(str(p.GetPath()).split("/")[-2:])
        print("  %-45s disable=%d padmesh=%s" % (rel, disabled,
                                                 None if padmesh is None else padmesh.GetName()))
        if padmesh is None or "inner_finger" not in nm:
            continue
        pad_jobs.append((str(p.GetPath()),
                         "left_inner_finger" if "left" in nm else "right_inner_finger"))

    # 第二趟：删旧 PadColl（圆柱）→ 建 PadBox（可见白垫）+ 每盒一根连杆。
    # Removal 必须在遍历列表外，否则列表里的其他 prim 句柄会随 RemovePrim 失效。
    for body_path, side in pad_jobs:
        rows = PAD_ROWS[side]
        old = stage.GetPrimAtPath(body_path + "/PadColl")
        if old:
            stage.RemovePrim(old.GetPath())
        box_path = body_path + "/PadBox"
        e0, e1, e2, c = _box_rows(rows)
        pts = []
        for iu in (0, 1):
            for iz in (0, 1):
                for iw in (0, 1):
                    pts.append(Gf.Vec3f(
                        c[0] + (2 * iu - 1) * 0.008 * e0[0] + (2 * iz - 1) * 0.008 * e1[0] + (2 * iw - 1) * 0.015 * e2[0],
                        c[1] + (2 * iu - 1) * 0.008 * e0[1] + (2 * iz - 1) * 0.008 * e1[1] + (2 * iw - 1) * 0.015 * e2[1],
                        c[2] + (2 * iu - 1) * 0.008 * e0[2] + (2 * iz - 1) * 0.008 * e1[2] + (2 * iw - 1) * 0.015 * e2[2]))
        box = UsdGeom.Mesh.Define(stage, box_path)
        box.GetPointsAttr().Set(pts)
        box.GetFaceVertexCountsAttr().Set([4] * 6)
        box.GetFaceVertexIndicesAttr().Set([4, 5, 7, 6, 0, 2, 3, 1, 2, 6, 7, 3,
                                            0, 1, 5, 4, 1, 3, 7, 5, 0, 4, 6, 2])
        box.GetSubdivisionSchemeAttr().Set("none")
        box.GetDoubleSidedAttr().Set(True)
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        UsdPhysics.CollisionAPI(box.GetPrim()).GetCollisionEnabledAttr().Set(True)
        UsdShade.MaterialBindingAPI.Apply(box.GetPrim())
        UsdShade.MaterialBindingAPI(box.GetPrim()).Bind(matw)
        # PadBox 是物理接触面；渲染交给官方 CAD 件（垫面与自身重合，见挂载解）。
        box.GetVisibilityAttr().Set("invisible")
        made.append(box_path)
        print("  PadBox[%d] %s (invisible)" % (len(made), box_path))

        # 官方 Robotiq CAD 指片 + 胶垫（robotiq_opensource DAE → npz，mm→m）。
        # 胶垫沿 mesh −y 前进 0.3mm：白胶垫微微凸出接触面，避免与指片共面闪烁。
        F = np.array(CAD_MOUNTS[side]).reshape(4, 4)
        _add_cad_mesh(stage, body_path + "/CADFinger", CAD_FINGER, F, matf)
        Fpad = F.copy()
        Fpad[:3, 3] += Fpad[:3, :3] @ np.array([0.0, -0.0003, 0.0])
        _add_cad_mesh(stage, body_path + "/CADPad", CAD_PAD, Fpad, matw)
        # 官方 outer_finger 刚性桥接件：URDF 零位关节 inner_finger←outer_finger
        # 原点 (0, 6.1, 47.1)mm（列约定，先取逆再右乘），补上指组到掌部间的连杆。
        Mio = np.eye(4)
        Mio[:3, 3] = (0.0, -0.0061, -0.0471)
        _add_cad_mesh(stage, body_path + "/CADOuterFinger", CAD_OUTER, F @ Mio, matf)
        print("  CADFinger+CADPad+CADOuterFinger %s" % body_path)

        # 旧的幻影连杆彻底移除（曾用来把垫盒接到腕心，现已由 CAD 指片取代）。
        old_strut = stage.GetPrimAtPath(body_path + "/PadStrut")
        if old_strut:
            stage.RemovePrim(old_strut.GetPath())

    # 掌部反冲挡墙（竖圆柱 r4×h14mm，与指垫同一 Cylinder 写法）：挂 base_link 下
    walls = 0
    XW = Gf.Matrix4d(1.0)
    for i, row in enumerate(PALM_WALL_X):
        XW.SetRow(i, Gf.Vec4d(*(tuple(row) + (0.0,) if len(row) == 3 else row)))
    for p in list(stage.Traverse()):
        if p.GetName() != "base_link" or not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        pp = str(p.GetPath())
        if "Robotiq" not in pp:
            continue
        w_path = p.GetPath().AppendChild("PalmWall")
        wcyl = UsdGeom.Cylinder.Define(stage, w_path)
        wcyl.GetRadiusAttr().Set(1.0)
        wcyl.GetHeightAttr().Set(1.0)
        wcyl.GetAxisAttr().Set("Z")
        xw = UsdGeom.Xformable(wcyl.GetPrim())
        ow = xw.GetTransformOp()
        if not ow:
            ow = xw.AddTransformOp()
        ow.Set(XW)
        UsdPhysics.CollisionAPI.Apply(wcyl.GetPrim())
        UsdPhysics.CollisionAPI(wcyl.GetPrim()).GetCollisionEnabledAttr().Set(True)
        UsdShade.MaterialBindingAPI.Apply(wcyl.GetPrim())
        UsdShade.MaterialBindingAPI(wcyl.GetPrim()).Bind(mat)
        # 挡墙是物理工装（离掌 ~20cm），渲染里只会是悬空灰板 → 只藏渲染，
        # 碰撞照旧由 CollisionAPI/物理管线解析。
        wcyl.GetVisibilityAttr().Set("invisible")
        walls += 1
        print("  PalmWall[%d] %s" % (walls, w_path))

    # 开局手指必须开爪，否则闭爪位下指垫互相穿插、首帧爆冲（角度单位：度）
    for prim in stage.Traverse():
        if prim.GetName() != "finger_joint":
            continue
        drv = UsdPhysics.DriveAPI.Get(prim, "angular")
        if drv is None:
            drv = UsdPhysics.DriveAPI.Apply(prim, "angular")
        a = drv.GetTargetPositionAttr()
        if not a:
            a = drv.CreateTargetPositionAttr(46.98)
        a.Set(46.98)
        print("  drive:", prim.GetPath(), "-> 46.98deg")

    stage.GetRootLayer().Export(dst)
    print("saved:", dst, "pads:", len(made))
    app.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
