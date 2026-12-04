# -*- coding: utf-8 -*-
"""v01.5 补丁的 GPU 落定探针：一次启动，四件事。

1) 静置：60 支 1.5 mL + 10 支 50 mL 管在补丁后从"不仿真"变成"真刚体"，
   开局 2.5 s 内是否安稳（位移/下落/飞出统计）；
2) 转子孔落定：开 5430 盖，1.5 mL 管从孔位锚点 +30 mm 自由落体，
   读到哪一层 —— 假说 A：转子网格是实心凸包 → 停在 ~1.046；
   假说 B：孔是真孔 → 穿到机壳顶 ~0.9969。v01.5 的 z_expect=1.0461 是按 A 写的；
3) 提筒位落定：开液氮罐盖，冻存管落 Canister_03，验证 1.2117；
4) B 架大管位落定：验证"等高组实测"借来的 0.8823 左右。

用法：
    D:/IsaacSim5/env/Scripts/python.exe scripts/probe_settle_v01.py
结果打印为表格；跑完自动关 app。
"""
import json
import math
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.timeline  # noqa: E402
import omni.physx  # noqa: E402
import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE = os.path.join(PROJ, "assets", "scenes", "biolab_main_v09.usda")
INV = os.path.join(PROJ, "outputs", "task_suite", "scene_inventory_biolab_main_v09.json")

ctx = omni.usd.get_context()
if not ctx.open_stage(SCENE):
    print("打不开：", SCENE)
    app.close()
    sys.exit(1)
stage = ctx.get_stage()
tl = omni.timeline.get_timeline_interface()
iface = omni.physx.get_physx_interface()


def raise_contact_capacity(stage, cap=16384):
    """补丁层把 620 个管碰撞体打开后，默认 GPU 接触缓冲每帧溢出
    （collisionStackSize buffer overflow，接触被丢、帧耗秒级）。
    eval 里 --gpu-cap 走的就是这份 PhysicalScene 属性；探针照抄。"""
    from pxr import Sdf
    try:
        from pxr import PhysxSchema
    except Exception:
        PhysxSchema = None
    sizes = {"gpuTotalAggregatePairsCapacity": cap,
             "gpuFoundLostAggregatePairsCapacity": cap,
             "gpuCollisionStackSize": 536870912}
    scenes = [q.GetPath() for q in stage.Traverse() if q.GetTypeName() == "PhysicsScene"]
    got = {}
    for sp in scenes:
        prim = stage.GetPrimAtPath(sp)
        vals = {}
        for nm, val in sizes.items():
            if PhysxSchema is not None:
                api = PhysxSchema.PhysxSceneAPI.Apply(prim)
                meth = getattr(api, "Create" + nm[0].upper() + nm[1:] + "Attr", None)
                if meth is not None:
                    meth(val)
            a = prim.GetAttribute("physxScene:" + nm)
            if not a:
                a = prim.CreateAttribute("physxScene:" + nm, Sdf.ValueTypeNames.UInt)
            a.Set(val)
            vals[nm] = a.Get()
        got[str(sp)] = vals
    return got


print("接触容量:", raise_contact_capacity(stage), flush=True)

inv = json.load(open(INV, encoding="utf-8"))
small = [r["path"] for r in inv["rigid_bodies"]
         if "/CentrifugeTubes/RackPool/Tube_R" in r["path"]]
big = [r["path"] for r in inv["rigid_bodies"]
       if r["path"].endswith("/TubeWithCap/Tube/Tube")]
slots = {a["path"]: a for a in inv["slot_anchors"]}


def pos_of(path):
    ret = iface.get_rigidbody_transformation(path)
    if ret is None:
        return None
    if isinstance(ret, dict):
        if ret.get("ret_val") is False or "position" not in ret:
            return None
        p = ret["position"]
        try:
            return (float(p[0]), float(p[1]), float(p[2]))
        except Exception:
            return None
    if isinstance(ret, (tuple, list)) and len(ret) == 2:
        p = ret[0]
    else:
        p = ret
    try:
        seq = list(p)
    except Exception:
        return None
    nums = [float(x) for x in seq if isinstance(x, (int, float))]
    return tuple(nums[:3]) if len(nums) >= 3 else None


def step(n):
    for _ in range(n):
        app.update()


def set_translate(path, xyz):
    prim = stage.GetPrimAtPath(path)
    xf = UsdGeom.Xformable(prim)
    for op in xf.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(tuple(xyz))
            return True
    op = xf.AddTranslateOp()
    op.Set(tuple(xyz))
    return True


PHASE = sys.argv[1] if len(sys.argv) > 1 else "all"   # settle | rotor | drop | joints | all


def phase_settle():
    print("=" * 88, flush=True)
    print("== 1) 静置：补丁后 70 支管是否安稳（2.5 s）==", flush=True)
    tl.stop()
    tl.play()
    step(5)
    a = {p: pos_of(p) for p in small + big}
    n_ok = sum(1 for v in a.values() if v)
    print("仿真体可读：%d / %d" % (n_ok, len(a)), flush=True)
    step(150)
    b = {p: pos_of(p) for p in small + big}

    worst = []
    for p in a:
        if not (a[p] and b[p]):
            continue
        d = max(abs(b[p][i] - a[p][i]) for i in range(3))
        worst.append((d, p))
    worst.sort(reverse=True)
    over = [(d, p) for d, p in worst if d > 0.01]
    print("位移 >10 mm 的管：%d / %d" % (len(over), len(worst)), flush=True)
    for d, p in over[:10]:
        print("   %+0.4f  %s" % (d, p.replace("/World/TaskArea/", "")), flush=True)
    zfall = [(b[p][2] - a[p][2], p) for p in a if a[p] and b[p]
             and b[p][2] - a[p][2] < -0.02]
    print("下落 >20 mm 的管：%d" % len(zfall), flush=True)
    for d, p in sorted(zfall)[:8]:
        print("   %+0.4f  %s" % (d, p.replace("/World/TaskArea/", "")), flush=True)


def drive(joint, attr, val):
    prim = stage.GetPrimAtPath(joint)
    at = prim.GetAttribute(attr)
    if not at or not at.IsValid():
        print("   !! %s 没有 %s" % (joint, attr))
        return
    at.Set(float(val))


def _qm(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _qc(q):
    return (q[0], -q[1], -q[2], -q[3])


def _qrot(q, v):
    w, x, y, z = q
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty,
            v[1] + w * ty + z * tx - x * tz,
            v[2] + w * tz + x * ty - y * tx)


def _ang(qrest, qnow, axis):
    rel = _qm(qnow, _qc(qrest))
    w, x, y, z = rel
    s = x * axis[0] + y * axis[1] + z * axis[2]
    a = math.degrees(2.0 * math.atan2(s, w))
    if a > 180.0:
        a -= 360.0
    elif a < -180.0:
        a += 360.0
    return a


def joint_bodies(joint):
    prim = stage.GetPrimAtPath(joint)
    out = []
    for rel in ("physics:body0", "physics:body1"):
        r = prim.GetRelationship(rel) if prim else None
        tg = r.GetTargets() if r and r.IsValid() else []
        out.append(str(tg[0]) if tg else None)
    return out[0], out[1]


def phase_c1000():
    """C1000 盖/压杆驱动增益与链序验证。

    2.6 首跑（读数误挂关节 prim → 恒 −360°）作废；修正版证明"压杆互锁"
    假设不成立：杆抬到 −16.21° 就顶住盖面，盖只到 −10.74° —— 是驱动
    maxForce=40 被 ~40 N·m 负载顶满。本相位按 YAML 链序直接复验：
    开盖（杆不动）→ 压杆 → 关盖 → 落杆。
    """
    print("=" * 88, flush=True)
    print("== 2.6) C1000 链序验证：开盖 → 压杆 → 关盖 → 落杆 ==", flush=True)
    LID = "/World/TaskArea/Stations/ThermalCycler/joints/lid"
    LEV = "/World/TaskArea/Stations/ThermalCycler/joints/lid_lever"
    AX = (0.0, -1.0, 0.0)
    tl.stop()
    # 读数必须落在 body1 上；关节 prim 本身的 xform 不随仿真更新（2.6 首跑误读成因）。
    lid_b1 = joint_bodies(LID)[1]
    lev_b1 = joint_bodies(LEV)[1]
    q1r_lid = quat_of(lid_b1) if lid_b1 else None
    q1r_lev = quat_of(lev_b1) if lev_b1 else None
    print("   body1: lid=%s lev=%s" % (lid_b1, lev_b1), flush=True)

    def read(tag):
        q1l = quat_of(lid_b1) if lid_b1 else None
        q1v = quat_of(lev_b1) if lev_b1 else None
        lid_rel = (_ang(q1r_lid, q1l, AX) if q1l and q1r_lid else float("nan"))
        lv = (_ang(q1r_lev, q1v, AX) if q1v and q1r_lev else float("nan"))
        print("   %-18s 盖 %+7.2f°  压杆 %+7.2f°" % (tag, lid_rel, lv), flush=True)
        return lid_rel, lv

    def go(steps):
        tl.play()
        step(steps)

    read("初始")
    drive(LID, "drive:angular:physics:targetPosition", -108.86)
    go(240)
    read("开盖后(期望盖-108.9)")
    tl.stop()
    drive(LEV, "drive:angular:physics:targetPosition", -53.86)
    go(180)
    read("压杆后(期望杆-53.9)")
    tl.stop()
    drive(LID, "drive:angular:physics:targetPosition", 0.0)
    go(180)
    read("关盖后(期望盖0)")
    tl.stop()
    drive(LEV, "drive:angular:physics:targetPosition", 0.0)
    go(180)
    read("落杆后(期望杆0)")
    for nm, p in (("lid", LID), ("lever", LEV)):
        pr = stage.GetPrimAtPath(p)
        vals = {a: pr.GetAttribute(a).Get() for a in
                ("drive:angular:physics:stiffness", "drive:angular:physics:damping",
                 "drive:angular:physics:maxForce") if pr.GetAttribute(a)}
        print("   %s drive: %s" % (nm, vals), flush=True)


def phase_joints():
    """驱动增益复验：三个被抬过 k 的关节各驱动到期望位，按 eval 同口径读数。
    C1000 压杆的 body0 = 盖（链式），要能区分"相对读数 / 世界读数"。"""
    print("=" * 88, flush=True)
    print("== 2.5) 驱动增益复验：C1000 盖/压杆、安全柜前窗（eval 同口径）==", flush=True)
    TL = "/World/TaskArea/Stations/ThermalCycler/joints/"
    SASH = "/World/TaskArea/Stations/AClass/BiosafetyCabinet/Joints/sash"
    specs = [
        (TL + "lid", (0.0, -1.0, 0.0), -108.86, "deg", 25.0),
        (TL + "lid_lever", (0.0, -1.0, 0.0), -53.86, "deg", 15.0),
        (SASH, (0.0, 0.0, 1.0), 0.16, "m", 0.03),
    ]
    tl.stop()
    rest = {}
    for jp, ax, exp, kind, tol in specs:
        b0, b1 = joint_bodies(jp)
        if not b1:
            print("   !! %s 没有 body1" % jp, flush=True)
            continue
        rest[jp] = {"b0": b0, "q0r": (quat_of(b0) if b0 else (1.0, 0.0, 0.0, 0.0)),
                    "q1r": quat_of(b1), "p1r": pos_of(b1)}
    for jp, ax, exp, kind, tol in specs:
        if jp in rest:   # 三条一起驱动：同时验证链式读数（盖动 + 压杆动）
            drive(jp, "drive:angular:physics:targetPosition" if kind == "deg"
                  else "drive:linear:physics:targetPosition", exp)
    tl.play()
    step(300)
    for jp, ax, exp, kind, tol in specs:
        if jp not in rest:
            continue
        rr = rest[jp]
        name = jp.replace("/World/TaskArea/Stations/", "")
        b1 = joint_bodies(jp)[1]
        if kind == "deg":
            q0 = quat_of(rr["b0"]) if rr["b0"] else (1.0, 0.0, 0.0, 0.0)
            q1 = quat_of(b1)
            if not (q0 and q1 and rr["q1r"] and rr["q0r"]):
                print("   !! %s 读不到姿态" % name, flush=True)
                continue
            world = _ang(rr["q1r"], q1, ax)
            qj = _qm(_qm(_qm(_qc(q0), q1), _qc(rr["q1r"])), rr["q0r"])
            axl = _qrot(_qc(rr["q0r"]), ax)
            rel = _ang((1.0, 0.0, 0.0, 0.0), qj, axl)
            ok = abs(rel - exp) <= tol
            print("   %-36s 相对 %+7.2f°  世界 %+7.2f°  期望 %+.2f°  差 %+6.2f°  %s"
                  % (name, rel, world, exp, rel - exp, "OK" if ok else "FAIL"),
                  flush=True)
        else:
            p1 = pos_of(b1)
            if not (p1 and rr["p1r"]):
                print("   !! %s 读不到位置" % name, flush=True)
                continue
            tr = ((p1[0] - rr["p1r"][0]) * ax[0] + (p1[1] - rr["p1r"][1]) * ax[1]
                  + (p1[2] - rr["p1r"][2]) * ax[2])
            ok = abs(tr - exp) <= tol
            print("   %-36s 行程 %+7.4f m  期望 %+0.3f m  差 %+7.4f m  %s"
                  % (name, tr, exp, tr - exp, "OK" if ok else "FAIL"), flush=True)


def quat_of(path):
    """与 eval_task_goal.as_quat 同口径：键是 rotation（carb.Float4，带 .w/.x/.y/.z）。"""
    ret = iface.get_rigidbody_transformation(path)
    if not isinstance(ret, dict) or ret.get("ret_val") is False:
        return None
    q = ret.get("rotation")
    if q is None:
        return None
    if all(hasattr(q, k) for k in "wxyz"):
        return (float(q.w), float(q.x), float(q.y), float(q.z))
    try:
        seq = [float(x) for x in q]
    except TypeError:
        return None
    return tuple(seq) if len(seq) == 4 else None


def tilt_deg(path):
    """body 的 +Z 与世界的夹角：0=直立，90=躺倒。四元数 wxyz。"""
    q = quat_of(path)
    if not q:
        return None
    w, x, y, z = q
    cz = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, cz))))


def drop(label, tube_path, slot_path, dz=0.03, frames=150):
    s = slots.get(slot_path)
    if s is None:
        print("   !! 槽位 %s 不在清单" % slot_path, flush=True)
        return
    tl.stop()
    ok = set_translate(tube_path, (s["pos"][0], s["pos"][1], s["pos"][2] + dz))
    tl.play()
    step(frames)
    p = pos_of(tube_path)
    if p is None:
        print("%-22s 读不到落定位置（不是仿真体？）" % label, flush=True)
        return
    tilt = tilt_deg(tube_path)
    ts = "  倾角=%.1f°" % tilt if tilt is not None else ""
    print("%-22s 锚点 z=%.4f  spawn+%.3f  落定 z=%.4f  Δ锚点=%+0.4f  xy漂移=(%.1f, %.1f) mm%s"
          % (label, s["pos"][2], dz, p[2], p[2] - s["pos"][2],
             1000 * (p[0] - s["pos"][0]), 1000 * (p[1] - s["pos"][1]), ts), flush=True)


if PHASE in ("all", "settle"):
    phase_settle()

print()
print("== 2) 开盖（5430 −98.72°，液氮罐 +120°）==", flush=True)
tl.stop()
drive("/World/TaskArea/Equipment/Centrifuge/Joints/LidJoint",
      "drive:angular:physics:targetPosition", -98.72)
drive("/World/TaskArea/Stations/AClass/LN2Dewar/Joints/dewar_lid",
      "drive:angular:physics:targetPosition", 120.0)
tl.play()
step(90)
print("   盖已驱动 90 帧", flush=True)

if PHASE in ("all", "joints"):
    phase_joints()

if PHASE in ("all", "c1000"):
    phase_c1000()

print()
print("== 3) 自由落体（各自 +30 mm，落 2.5 s）==", flush=True)
if PHASE in ("all", "rotor"):
    # 证据链：+30 mm 摔入 → 弹跳倒伏径向外滚 12 cm；孔口(+20.5 mm)/孔内上段(+8 mm)
    # 释放同样倒伏滚出（80–180 mm）；+6 mm 深处 spawn 直接穿透锥壁被弹飞
    # （落定 z=−2520）。锥孔座深半径≈管半径（都是 2.9 mm 量级）＝刀锋接触。
    # 这轮测准静态：座面接触上方 1 mm / 5 mm 释放，看能不能站住。
    drop("槽19 座面上1mm", small[0],
         "/World/TaskArea/Equipment/Centrifuge/Rotor/Frames/TubeSlots/Slot_19",
         dz=0.0054)
    drop("槽05 座面上5mm", small[1],
         "/World/TaskArea/Equipment/Centrifuge/Rotor/Frames/TubeSlots/Slot_05",
         dz=0.010)
if PHASE in ("all", "drop"):
    drop("提筒位 Canister_03", "/World/TaskArea/Stations/Cryovial",
         "/World/TaskArea/Stations/AClass/LN2Dewar/SlotAnchors/Canister_03")
    big_tube = [p for p in big if "Tube_A01" in p] or big
    drop("B 架大管位 Slot_A01", big_tube[0],
         "/World/TaskArea/Fixtures/TubeRack_B/SlotAnchorsLarge/Slot_A01")

tl.stop()
print()
print("探针结束", flush=True)
app.close()
