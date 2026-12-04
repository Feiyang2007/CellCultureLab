# -*- coding: utf-8 -*-
"""演示质量自动分级（未跟踪）：扫描 demo 目录全部 hdf5 + 配套录制日志，
按 conv 残差 / 动作标签污染 / 判读 verdict 给每条演示打 A/B/C 层。

输入约定（与 run_record_isolated.py 产物一致）：
  <demo>/reachable_<tid>.hdf5            seed 0（日志 log_recarm_<tid>.txt）
  <demo>/reachable_<tid>_seed<N>.hdf5    seed N（日志 log_recarm_s<N>_<tid>.txt）

规则（对每条演示）：
  C：approach 残差 >0.3 m（腕部够不着，演示靠物体钉位传送）；
     或 actions_joint 含非有限值 / 单步跳变 >6 rad（>2π：关节角回绕或 PhysX
     爆链写进标签；spatial_07_s9 实测 7.8 为 ±2π 回绕，spatial_09_s0 6954 爆链；
     合法快速腕翻实测 ≤2.6 rad/步）；
     或 Invalid PhysX ≥50 条且搬运 legs >0.15（日志和搬运双污染的爆链嫌疑）
  B：搬运 legs 残差 >0.15 m（个别腿丢跟踪，靠末端钉位交付，但标签干净）
  A：腕部真实到达、搬运全程跟踪、标签干净
"""
import argparse
import glob
import json
import os
import re

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)

_RE_APPROACH = re.compile(
    r"\[arc_arm_conv\]\s+approach=\((\d+),([\d.]+)\)\+\((\d+),([\d.]+)\)"
    r"(?:\s+legs=\[(.*?)\])?")
_RE_LEG = re.compile(r"\((\d+),\s*([\d.]+)\)")

C_APPR = 0.30    # 腕部够不着阈值（米）
B_LEGS = 0.15    # 搬运腿丢跟踪阈值（米）
C_STEP = 6.0     # 动作单步跳变阈值（rad；>2π≈6.28 必为关节角回绕/爆链：
                 # 合法快速腕翻实测 ≤2.6，spatial_07_s9 实测 7.8 为 ±2π 回绕）
C_INVALID = 50   # Invalid PhysX 条数（与 legs 双污染时才判 C）


def _parse_log(path):
    appr_max, legs_max, invalid = None, 0.0, 0
    if not os.path.exists(path):
        return appr_max, legs_max, invalid
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Invalid PhysX transform" in line:
                invalid += 1
                continue
            m = _RE_APPROACH.search(line)
            if not m:
                continue
            a1, a2 = float(m.group(2)), float(m.group(4))
            appr_max = max(a1, a2) if appr_max is None else max(appr_max, a1, a2)
            if m.group(5):
                for _, e in _RE_LEG.findall(m.group(5)):
                    legs_max = max(legs_max, float(e))
    return appr_max, legs_max, invalid


def _tier(appr, legs, invalid, finite, max_step):
    if not finite or max_step > C_STEP:
        return "C"
    if appr is not None and appr > C_APPR:
        return "C"
    if invalid >= C_INVALID and legs > B_LEGS:
        return "C"
    if legs > B_LEGS:
        return "B"
    return "A"


def _seed_of(fname, tid):
    tail = fname[len("reachable_"):-len(".hdf5")]
    if tail == tid:
        return 0
    m = re.fullmatch(re.escape(tid) + r"_seed(\d+)", tail)
    return int(m.group(1)) if m else None


def _find_log(tid, seed):
    if seed == 0:
        p = os.path.join(PROJ, "outputs", "log_recarm_%s.txt" % tid)
        return p if os.path.exists(p) else None
    cands = glob.glob(os.path.join(PROJ, "outputs",
                                   "log_recarm*_s%d_%s.txt" % (seed, tid)))
    if not cands:  # 兼容非 s<N> 前缀命名
        cands = [p for p in glob.glob(os.path.join(PROJ, "outputs",
                                                   "log_recarm*%s.txt" % tid))
                 if _seed_of(os.path.basename(p).replace("log_recarm", "reachable"),
                             tid) == seed]
    return cands[0] if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=os.path.join(PROJ, "outputs", "demo_arm_v015"))
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.demo, "reachable_*.hdf5")))
    rows = []
    for p in files:
        fname = os.path.basename(p)
        stem = fname[len("reachable_"):-len(".hdf5")]
        tid = re.sub(r"_seed\d+$", "", stem)
        seed = _seed_of(fname, tid)
        if seed is None:
            continue
        log = _find_log(tid, seed)
        appr, legs, invalid = _parse_log(log) if log else (None, 0.0, 0)
        verdict, nfr, nimg = "?", None, None
        finite, max_step = True, 0.0
        try:
            with h5py.File(p, "r") as f:
                d = f["data"]
                verdict = str(d.attrs.get("success_verdict", "?"))
                nfr = int(d["actions_joint"].shape[0]) if "actions_joint" in d \
                    else int(d["actions"].shape[0])
                keys = json.loads(d.attrs.get("image_keys", "[]"))
                nimg = int(sum(d[k].shape[0] for k in keys if k in d))
                ak = "actions_joint" if "actions_joint" in d else "actions"
                arr = np.asarray(d[ak][()], dtype=np.float64)
                finite = bool(np.isfinite(arr).all())
                if len(arr) > 1:
                    max_step = float(np.abs(np.diff(arr[..., :6], axis=0)).max()) \
                        if arr.shape[-1] >= 6 else float(np.abs(np.diff(arr, axis=0)).max())
        except Exception as e:
            verdict = "broken:%r" % e
            finite = False
        tier = _tier(appr, legs, invalid, finite, max_step)
        rows.append({
            "id": tid, "seed": seed, "file": os.path.basename(p),
            "frames": nfr, "images": nimg, "verdict": verdict,
            "appr_max": None if appr is None else round(appr, 4),
            "legs_max": round(legs, 4), "invalid_physx": invalid,
            "actions_finite": finite, "max_step_joint": round(max_step, 3),
            "tier": tier,
            "log": None if not log else os.path.relpath(log, PROJ).replace("\\", "/"),
        })

    out = {"demo_dir": os.path.relpath(a.demo, PROJ).replace("\\", "/"),
           "rules": {"C_appr_gt": C_APPR, "C_step_gt": C_STEP,
                     "C_invalid_ge_and_legs_gt": [C_INVALID, B_LEGS],
                     "B_legs_gt": B_LEGS},
           "rows": rows}
    dst = os.path.join(a.demo, "demo_quality.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # —— stdout 汇总 ——
    by_task = {}
    for r in rows:
        by_task.setdefault(r["id"], []).append(r)
    print("%-12s %-28s %-30s" % ("task", "seed:tier(verdict)", "appr/legs/invalid"))
    tally = {}
    for tid in sorted(by_task):
        rs = sorted(by_task[tid], key=lambda r: r["seed"])
        parts = []
        for r in rs:
            tally[r["tier"]] = tally.get(r["tier"], 0) + 1
            parts.append("s%d:%s%s" % (r["seed"], r["tier"],
                                       "" if r["verdict"] == "well-formed" else "!"))
        print("%-12s %s" % (tid, " ".join(parts)))
    print("合计：%s  演示总数 %d" % (json.dumps(tally), len(rows)))
    print("→", os.path.relpath(dst, PROJ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
