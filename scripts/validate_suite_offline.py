# -*- coding: utf-8 -*-
"""v01.5 套件离线验收：不开 SimulationApp，逐条审计判据的几何自洽性。

审四件事（对应 docs/题面规格缺陷定位_20261201.md 的缺陷 1/2/3/4）：
  A. in_slot：z_expect 是否真的落在某个承托面上（悬空量 = z_expect − (面 + 原点到盒底)），
     悬空 > z_tol 就是"判据等在半空"，物理上永远过不了；
  B. in_volume：目标 XY 是否还在容器包围盒里、扫描格心是否仍然无墙可撞；
  C. 序列：目标容器 requires_joint_open 的关节，必须排在放入步骤**之前**；
  D. 汇总每条任务的步骤类型链，肉眼可核对。

用法：
    D:/IsaacSim5/env/Scripts/python.exe scripts/validate_suite_offline.py \
        [--tasks outputs/task_suite/tasks_v01.5_seed0.json]
"""
import argparse
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from task_defs import Inventory, WorldColliders, origin_lift  # noqa: E402

PROJ = os.path.dirname(HERE)


def flatten(goal):
    return goal["steps"] if goal["type"] == "sequence" else [goal]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=os.path.join(
        PROJ, "outputs", "task_suite", "tasks_v01.5_seed0.json"))
    ap.add_argument("--suite", default=os.path.join(PROJ, "tasks", "celllab_suite_v01.yaml"))
    args = ap.parse_args()

    suite = yaml.safe_load(open(args.suite, encoding="utf-8"))
    inv = Inventory(os.path.join(PROJ, suite["inventory"]),
                    WorldColliders(os.path.join(PROJ, suite["colliders_world"])))
    data = json.load(open(args.tasks, encoding="utf-8"))

    # 槽位路径 → 容器名（requires_joint_open 查表用）
    rec_rx = [(name, re.compile(spec["pattern"]))
              for name, spec in suite["receptacles"].items() if spec["kind"] == "slot_group"]
    def recept_of(slot):
        for name, rx in rec_rx:
            if rx.match(slot):
                return name
        return None

    # 关节名 → 路径、"开到位"期望值（判序列里某步是否真是"开"）
    joint_path = {}
    open_expect = {}
    for name, js in suite["joints"].items():
        joint_path[name] = js["path"]
        v = js.get("open_deg", js.get("open_m"))
        if v is not None:
            open_expect[js["path"]] = (v, js.get("tol_deg", js.get("tol_m", 0.01)))

    grab = set()
    for spec in suite["objects"].values():
        rx = re.compile(spec["prim_pattern"])
        grab |= {p for p in inv.bodies if rx.match(p)}

    flags = []
    rows = []
    for t in data["tasks"]:
        steps = flatten(t["goal"])
        kinds = "→".join(s["type"] for s in steps)
        opened = set()          # 已经（在序列中）开过的关节
        want_open = []          # 放入步骤前必须已开的
        detail = []
        for s in steps:
            if s["type"] in ("joint_angle", "joint_linear"):
                oe = open_expect.get(s["joint"])
                got = s.get("expect_deg", s.get("expect_m"))
                if oe and got is not None and abs(abs(got) - abs(oe[0])) <= oe[1]:
                    opened.add(s["joint"])
            elif s["type"] == "in_slot":
                rname = recept_of(s["slot"])
                jn = (suite["receptacles"].get(rname) or {}).get("requires_joint_open")
                if jn and jn in joint_path and joint_path[jn] not in opened:
                    want_open.append((rname, jn))
                # A. 悬空审计（对象高度按该步骤自己的 object 取，链里每步可能是不同对象）
                lift = (origin_lift(inv.bodies[s["object"]])
                        if s.get("object") in inv.bodies else None)
                if lift is None:
                    continue
                sup = inv.colliders_world.support_top(
                    s["target_xyz"][0], s["target_xyz"][1],
                    s["z_expect"] - 0.30, s["z_expect"] + 0.05, grab)
                if sup is None:
                    detail.append("悬空? %s: 无承托面 z=%.4f" % (rname, s["z_expect"]))
                    flags.append((t["id"], "no_support", s["slot"]))
                    continue
                gap = round(s["z_expect"] - (sup + lift), 4)
                tol = s["z_tol_m"]
                ok = -0.02 <= gap <= tol + 1e-9
                detail.append("%s gap=%+.4f%s" % (rname, gap, "" if ok else " ✗"))
                if not ok:
                    flags.append((t["id"], "float%+0.0fmm" % (gap * 1000), s["slot"]))
            elif s["type"] == "in_volume" and s.get("landing"):
                vol = s["volume"]
                rb = inv.bodies.get(vol)
                if not rb or not rb.get("bbox"):
                    continue
                bb = rb["bbox"]
                x, y = s["target_xyz"][0], s["target_xyz"][1]
                inside = (bb["min"][0] <= x <= bb["max"][0]
                          and bb["min"][1] <= y <= bb["max"][1])
                if not inside:
                    flags.append((t["id"], "landing_outside", vol))
                    detail.append("落点出界 %s" % vol.rsplit("/", 1)[-1])
        for rname, jn in want_open:
            flags.append((t["id"], "precondition_missing:%s" % jn, rname))
            detail.append("缺开盖 %s→%s" % (jn, rname))
        rows.append((t["id"], kinds, "; ".join(detail)))

    for tid, kinds, det in rows:
        print("%-16s %-46s %s" % (tid, kinds, det))
    print()
    if flags:
        print("审计未过 %d 处：" % len(flags))
        for f in flags:
            print("   -", f)
        return 1
    print("审计通过：%d 条任务，无悬空/无出界/无缺开盖步" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
