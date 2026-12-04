# -*- coding: utf-8 -*-
"""生成「单资产独立展示」场景 overlay + 任务套件（未跟踪，不改已提交文件）。

思路：每个资产一个 overlay 根层，subLayers 整包 v09 场景；
用 active=false 停掉全部夹具、其余耗材与散件，只留目标件
（1.5 mL 管/冻存管/皿/板/试剂槽平移到台面展示位；50 mL 管留在
A 管架、目标 B 管架；枪头留在 96 位架）。任务套件用 --scene 逐题盖场景。

产物：
  outputs/scenes/asset_<name>.usda            7 个 overlay
  outputs/task_suite/tasks_v01.5_assets_seed0.json
"""
import json
import os

from pxr import Usd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
SCENE_DIR = os.path.join(HERE, "scenes")
SUITE_DIR = os.path.join(HERE, "task_suite")
BASE_SCENE_REL = "../../assets/scenes/biolab_main_v09.usda"

TABLE_TOP = 0.8717   # TableTopCollision_Physics 顶面（v01.5 判据口径）
STAGE_Z0 = round(TABLE_TOP + 0.002, 4)          # origin_lift=0 的件
STAGE_Z_PLATE = round(TABLE_TOP + 0.002 + 0.0101, 4)  # 96 孔板原点在几何中心
S = (-1.60, -1.50)   # 展示位：相机中心附近、机器臂 0.47 m
D = (-1.36, -1.46)   # 目标位：0.63 m

VOLLIB = "/World/Environment/Lab_021/TableTopCollision_Physics"

# 散件（Stations 下直接定义的耗材）——除保留者外全部停用
STATION_LOOSE = ["TipBox24", "Cryovial", "WellPlate96", "Dish100", "PlateRack60"] + \
    ["Cryovial_%d" % i for i in range(1, 7)] + ["Dish100_1", "Dish100_2", "WellPlate96_1"]

FIXTURES = ["TipRack200uL", "PipetteRack", "TubeRack", "CentrifugeTubeRack", "TubeRack_B"]


def _stage():
    return Usd.Stage.Open(os.path.join(PROJ, "assets", "scenes",
                                       "biolab_main_v09.usda"))


def _kids(st, path):
    p = st.GetPrimAtPath(path)
    return [c.GetName() for c in p.GetChildren()] if p else []


def build_lists(st):
    """从舞台实名字典：各组的成员名（避免硬编码 60/96 个名字）。"""
    return {
        "centrifuge": _kids(st, "/World/TaskArea/Objects/CentrifugeTubes/RackPool"),
        "tubes50": _kids(st, "/World/TaskArea/Objects/Tubes/RackPoolLarge"),
        "tips": _kids(st, "/World/TaskArea/Objects/Tips/RackPool"),
    }


def overlay_text(deactivate, relocations, title):
    """deactivate: [(path, 注释)]；relocations: [(path, (x,y,z), 注释)]。

    USDA 里 over 只允许单段名字：绝对路径必须拆成嵌套 over 块。
    """
    root = {}

    def node(path):
        cur = {"kids": root}
        for seg in path.strip("/").split("/"):
            cur = cur["kids"].setdefault(
                seg, {"meta": [], "lines": [], "kids": {}})
        return cur

    for path, note in deactivate:
        n = node(path)
        n["meta"].append("active = false")
        n["lines"].append("# " + note)
    for path, xyz, note in relocations:
        n = node(path)
        n["lines"].append("# " + note)
        # 目标 prim 的 xformOpOrder 里本来就有 translate，不覆盖整条 order
        n["lines"].append("double3 xformOp:translate = (%.4f, %.4f, %.4f)"
                          % (xyz[0], xyz[1], xyz[2]))

    L = []
    L.append("#usda 1.0")
    L.append("(")
    L.append("    metersPerUnit = 1")
    L.append("    subLayers = [")
    L.append("        @%s@" % BASE_SCENE_REL)
    L.append("    ]")
    L.append("    upAxis = \"Z\"")
    L.append(")")
    L.append("")
    L.append("# %s（生成物：overlay 只停用/移位，不改基础场景）" % title)

    def emit(name, nd, depth):
        pad = "    " * depth
        head = '%sover "%s"' % (pad, name)
        if nd["meta"]:
            head += " (\n" + "".join("%s    %s\n" % (pad, m)
                                     for m in nd["meta"]) + pad + ")"
        L.append(head)
        L.append(pad + "{")
        for ln in nd["lines"]:
            L.append(pad + "    " + ln)
        for k in sorted(nd["kids"]):
            emit(k, nd["kids"][k], depth + 1)
        L.append(pad + "}")
        L.append("")

    for k in sorted(root):
        emit(k, root[k], 0)
    return "\n".join(L) + "\n"


def deact_common(names, keep_obj=(), keep_fixtures=(), keep_station_loose=()):
    """通用停用清单：其余耗材、其余夹具、其余散件。"""
    out = []
    spec = {  # 组键 → (组名, 成员子路径, 成员清单)
        "centrifuge": ("CentrifugeTubes", "RackPool", names["centrifuge"]),
        "tubes50": ("Tubes", "RackPoolLarge", names["tubes50"]),
        "tips": ("Tips", "RackPool", names["tips"]),
    }
    kept = set(keep_obj)
    for g, (group, sub, members) in spec.items():
        base = "/World/TaskArea/Objects/%s/%s" % (group, sub)
        if not any(k.startswith(g + "/") for k in kept):
            out.append(("/World/TaskArea/Objects/" + group, "整组耗材停用"))
            continue
        for m in members:
            if (g + "/" + m) in kept:
                continue
            out.append((base + "/" + m, "非目标件停用"))
    for fx in FIXTURES:
        if fx in keep_fixtures:
            continue
        out.append(("/World/TaskArea/Fixtures/" + fx, "夹具停用（去掉架/槽碰撞）"))
    for s in STATION_LOOSE:
        if s in keep_station_loose:
            continue
        out.append(("/World/TaskArea/Stations/" + s, "非目标散件停用"))
    if "Reservoir" not in keep_station_loose:
        out.append(("/World/TaskArea/CultureMedia", "试剂槽停用"))
    return out


def mk_goal_bench(prim, tgt_xy, z, xy_tol=0.03, z_tol=0.005, fpt=(12.4, 12.4)):
    return {
        "type": "in_volume",
        "object": prim,
        "volume": VOLLIB,
        "on_surface": True,
        "target_xyz": [tgt_xy[0], tgt_xy[1], z],
        "xy_tol_m": xy_tol,
        "z_expect": z,
        "z_tol_m": z_tol,
        "footprint_mm": [fpt[0], fpt[1]],
        "z_off_src": "computed:台面顶+2mm+盒底到原点",
        "oracle_pose_xyz": [tgt_xy[0], tgt_xy[1], z],
    }


def mk_task(tid, cn, lang, init, goal, scene_rel):
    return {"id": tid, "suite": "assets", "template": 0, "cn": cn,
            "language": lang, "init": [init], "goal": goal, "scene": scene_rel}


def main():
    os.makedirs(SCENE_DIR, exist_ok=True)
    st = _stage()
    names = build_lists(st)

    tasks = []

    # --- 01 1.5 mL 管：架中 → 台面展示位 → 目标位 ---
    prim15 = "/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R03_C11"
    deact = deact_common(names, keep_obj=("centrifuge/Tube_R03_C11",))
    reloc = [(prim15, (S[0], S[1], STAGE_Z0), "目标件移到台面展示位")]
    text = overlay_text(deact, reloc, "asset_tube_1p5ml")
    open(os.path.join(SCENE_DIR, "asset_tube_1p5ml.usda"), "w",
         encoding="utf-8").write(text)
    tasks.append(mk_task(
        "asset_tube1p5", "单件展示",
        "把1.5 mL 微量离心管从台面上拿起来，放到旁边的空位上。",
        {"object": "tube_1p5ml", "object_cn": "1.5 mL 微量离心管",
         "prim": prim15, "label": "Tube_R03_C11",
         "slot": "/World/TaskArea/Fixtures/CentrifugeTubeRack/CentrifugeTubeRack60/Frames/TubeSlots/Slot_R03_C11",
         "authored_pos": [S[0], S[1], STAGE_Z0],
         "grasp_z_offset": 0.02, "size": [0.0124, 0.0124, 0.0446]},
        mk_goal_bench(prim15, D, STAGE_Z0),
        "outputs/scenes/asset_tube_1p5ml.usda"))

    # --- 02 50 mL 管：A 管架 → B 管架 B05（两架保留，其余全清）---
    prim50 = "/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_A03/TubeWithCap/Tube/Tube"
    deact = deact_common(names, keep_obj=("tubes50/Tube_A03",),
                         keep_fixtures=("TubeRack", "TubeRack_B"))
    deact.append(("/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_A03/TubeWithCap/Cap",
                  "目标管的盖子不参与展示（避免取管后原地掉落）"))
    text = overlay_text(deact, [], "asset_tube_50ml")
    open(os.path.join(SCENE_DIR, "asset_tube_50ml.usda"), "w",
         encoding="utf-8").write(text)
    tasks.append(mk_task(
        "asset_tube50", "单件展示",
        "把50 mL 离心管从A 号管架取出来，放进B 号管架的B05 位。",
        {"object": "tube_50ml", "object_cn": "50 mL 离心管",
         "prim": prim50, "label": "TubeWithCap",
         "slot": "/World/TaskArea/Fixtures/TubeRack/SlotAnchorsLarge/Slot_A03",
         "authored_pos": [-1.6582, -1.4302, 0.8823],
         "grasp_z_offset": 0.045, "size": [0.0291, 0.0291, 0.1146]},
        {"type": "in_slot", "object": prim50,
         "slot": "/World/TaskArea/Fixtures/TubeRack_B/SlotAnchorsLarge/Slot_B05",
         "target_xyz": [-1.3854, -1.6154, 0.8823],
         "xy_tol_m": 0.012, "z_off_m": -0.0496, "z_expect": 0.8823,
         "z_tol_m": 0.024,
         "oracle_pose_xyz": [-1.3854, -1.6154, 0.8823],
         "release_z_m": 0.012, "z_off_src": "等高组实测"},
        "outputs/scenes/asset_tube_50ml.usda"))

    # --- 03 200 µL 枪头：96 位架 → 台面（终态躺倒，官方口径）---
    primtip = "/World/TaskArea/Objects/Tips/RackPool/Tip_B04"
    deact = deact_common(names, keep_obj=("tips/Tip_B04",),
                         keep_fixtures=("TipRack200uL",))
    text = overlay_text(deact, [], "asset_tip_200ul")
    open(os.path.join(SCENE_DIR, "asset_tip_200ul.usda"), "w",
         encoding="utf-8").write(text)
    tip_t = (-1.55, -1.30)
    tasks.append(mk_task(
        "asset_tip200", "单件展示",
        "把200 µL 枪头从96 位枪头架取出来，放到实验台面空着的地方。",
        {"object": "tip_200ul", "object_cn": "200 µL 枪头",
         "prim": primtip, "label": "Tip_B04",
         "slot": "/World/TaskArea/Fixtures/TipRack200uL/SlotAnchors/Slot_B04",
         "authored_pos": [-1.4765, -1.1759, 0.9254],
         "grasp_z_offset": 0.03, "size": [0.0058, 0.0057, 0.05]},
        {"type": "in_volume", "object": primtip, "volume": VOLLIB,
         "on_surface": True,
         "target_xyz": [tip_t[0], tip_t[1], 0.8761],
         "xy_tol_m": 0.035, "z_expect": 0.8761, "z_tol_m": 0.02,
         "footprint_mm": [5.8, 5.7],
         "z_off_src": "computed:台面顶+躺倒原点高（锥形件终态=躺倒）",
         "oracle_pose_xyz": [tip_t[0] + 0.05, tip_t[1], 0.9237]},
        "outputs/scenes/asset_tip_200ul.usda"))

    # --- 04 冻存管 ---
    primcv = "/World/TaskArea/Stations/Cryovial_3"
    deact = deact_common(names, keep_station_loose=("Cryovial_3",))
    reloc = [(primcv, (S[0], S[1], STAGE_Z0), "目标件移到台面展示位")]
    text = overlay_text(deact, reloc, "asset_cryovial")
    open(os.path.join(SCENE_DIR, "asset_cryovial.usda"), "w",
         encoding="utf-8").write(text)
    tasks.append(mk_task(
        "asset_cryovial", "单件展示",
        "把冻存管从台面上拿起来，放到旁边的空位上。",
        {"object": "cryovial", "object_cn": "冻存管",
         "prim": primcv, "label": "Cryovial_3",
         "slot": "/World/TaskArea/Stations/AClass/CryoBox25/SlotAnchors/BoxSlots_02",
         "authored_pos": [S[0], S[1], STAGE_Z0],
         "grasp_z_offset": 0.015, "size": [0.0108, 0.0108, 0.0349]},
        mk_goal_bench(primcv, D, STAGE_Z0, fpt=(10.8, 10.8)),
        "outputs/scenes/asset_cryovial.usda"))

    # --- 05 100 mm 皿 ---
    primdish = "/World/TaskArea/Stations/Dish100"
    deact = deact_common(names, keep_station_loose=("Dish100",))
    reloc = [(primdish, (S[0], S[1], STAGE_Z0), "目标件移到台面展示位")]
    text = overlay_text(deact, reloc, "asset_dish_100mm")
    open(os.path.join(SCENE_DIR, "asset_dish_100mm.usda"), "w",
         encoding="utf-8").write(text)
    tasks.append(mk_task(
        "asset_dish100", "单件展示",
        "把100 mm 细胞培养皿从台面上拿起来，放到旁边的空位上。",
        {"object": "dish_100mm", "object_cn": "100 mm 细胞培养皿",
         "prim": primdish, "label": "Dish100",
         "slot": "",
         "authored_pos": [S[0], S[1], STAGE_Z0],
         "grasp_z_offset": 0.004, "size": [0.089, 0.0889, 0.02]},
        mk_goal_bench(primdish, D, STAGE_Z0, fpt=(89.0, 88.9)),
        "outputs/scenes/asset_dish_100mm.usda"))

    # --- 06 96 孔板（原点在几何中心：lift=0.0101）---
    primwp = "/World/TaskArea/Stations/WellPlate96"
    deact = deact_common(names, keep_station_loose=("WellPlate96",))
    reloc = [(primwp, (S[0], S[1], STAGE_Z_PLATE), "目标件移到台面展示位")]
    text = overlay_text(deact, reloc, "asset_wellplate_96")
    open(os.path.join(SCENE_DIR, "asset_wellplate_96.usda"), "w",
         encoding="utf-8").write(text)
    tasks.append(mk_task(
        "asset_wellplate96", "单件展示",
        "把96 孔板从台面上拿起来，放到旁边的空位上。",
        {"object": "wellplate_96", "object_cn": "96 孔板",
         "prim": primwp, "label": "WellPlate96",
         "slot": "",
         "authored_pos": [S[0], S[1], STAGE_Z_PLATE],
         "grasp_z_offset": 0.006, "size": [0.12, 0.08, 0.0202]},
        mk_goal_bench(primwp, D, STAGE_Z_PLATE, fpt=(120.0, 80.0)),
        "outputs/scenes/asset_wellplate_96.usda"))

    # --- 07 试剂槽 ---
    primres = "/World/TaskArea/CultureMedia/Reservoir"
    deact = deact_common(names, keep_station_loose=("Reservoir",))
    reloc = [(primres, (S[0], S[1], STAGE_Z0), "目标件移到台面展示位")]
    text = overlay_text(deact, reloc, "asset_reservoir")
    open(os.path.join(SCENE_DIR, "asset_reservoir.usda"), "w",
         encoding="utf-8").write(text)
    tasks.append(mk_task(
        "asset_reservoir", "单件展示",
        "把试剂槽从台面上拿起来，放到旁边的空位上。",
        {"object": "media_reservoir", "object_cn": "试剂槽",
         "prim": primres, "label": "Reservoir",
         "slot": "",
         "authored_pos": [S[0], S[1], STAGE_Z0],
         "grasp_z_offset": 0.01, "size": [0.06, 0.04, 0.023]},
        mk_goal_bench(primres, D, STAGE_Z0, fpt=(60.0, 40.0)),
        "outputs/scenes/asset_reservoir.usda"))

    suite = {
        "version": "v01.5_assets",
        "seed": 0,
        "base_scene": "assets/scenes/biolab_main_v09.usda",
        "worktop_z": 0.873,
        "n_tasks": len(tasks),
        "by_suite": {"assets": len(tasks)},
        "tasks": tasks,
        "blocked_capabilities": [],
        "difficulty": {},
    }
    dst = os.path.join(SUITE_DIR, "tasks_v01.5_assets_seed0.json")
    json.dump(suite, open(dst, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    print("写出 %d 个 overlay + %s" % (len(tasks), dst))


if __name__ == "__main__":
    main()
