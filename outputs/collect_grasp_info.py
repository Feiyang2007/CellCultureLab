# -*- coding: utf-8 -*-
"""从展示批录的逐题教师日志提取抓取方式与物理证据，写给 make_asset_videos。

用法：python outputs/collect_grasp_info.py
产物：outputs/grasp_info_assets.json
  {"asset_tube1p5": {"mode": "physics", "fj": 0.1769, "dz": 0.0541,
                     "log": "log_closeup_asset_tube1p5.txt"},
   "asset_dish100": {"mode": "kinematic"}, ...}
fj = settle 段实际指关节（受阻证据）；dz = 提升段物体位移（grasp 判据）。
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["asset_tube1p5", "asset_tube50", "asset_tip200", "asset_cryovial",
         "asset_dish100", "asset_wellplate96", "asset_reservoir"]

RE_FJ = re.compile(r"DONE \S+\s+fj_block=([-\d.]+)")
RE_LIFT = re.compile(r"STAGE lift obj=\[[^\]]+\] dz=([-+\d.]+)")
RE_WELD = re.compile(r"STAGE weld mode=(\w+)")
RE_SLACK = re.compile(r"STAGE weld .*?gap=([-\d.]+) width=([-\d.]+)")
RE_SLIP = re.compile(r"STAGE carry slip=([-\d.]+)")
RE_START = re.compile(r"\[grasp\] START")
RE_PUSH = re.compile(
    r"STAGE push iters=(\d+) dist=([\d.]+).*?touched=(True|False)")
RE_PSTALL = re.compile(r"PUSH_STALL|PUSH_NO_TOUCH|PUSH_OBJ_LOST|PUSH_PREP_SHORT")


def read_log(tid):
    p = os.path.join(HERE, "log_closeup_%s.txt" % tid)
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def main():
    out = {}
    for tid in ORDER:
        txt = read_log(tid)
        info = {"mode": "kinematic", "log": "log_closeup_%s.txt" % tid}
        mf = RE_FJ.search(txt)
        ml = RE_LIFT.search(txt)
        mw = RE_WELD.search(txt)
        ms = RE_SLACK.search(txt)
        mp = RE_SLIP.search(txt)
        if mw:
            info["weld"] = mw.group(1)
            if ms:
                gap, width = float(ms.group(1)), float(ms.group(2))
                info.update(gap=round(gap, 4), width=round(width, 4),
                            slack=round(gap - width, 4))
        if mp:
            info["slip"] = round(float(mp.group(1)), 4)
        mps = None
        for m in RE_PUSH.finditer(txt):
            mps = m  # 重试后的最后一条为准（PUSH_RETRY 会再推一次）
        if mps:
            info.update(mode="push",
                        push_dist=round(float(mps.group(2)), 4),
                        push_touched=mps.group(3) == "True",
                        push_stall=bool(RE_PSTALL.search(txt)))
        elif mf and ml and not mw:
            fj = float(mf.group(1))
            dz = float(ml.group(1))
            # 物体真被提起来了才算物理抓取；fj 只是"指部受阻"，桌反力压
            # 塌指部（reservoir fj 0.09 << cmd 0.63）也会让 fj>0
            if fj > 0.0 and dz >= 0.02:
                info.update(mode="physics", fj=round(fj, 4),
                            dz=round(dz, 4))
        elif not mw and RE_START.search(txt) and not (
                mf and ml and float(mf.group(1)) > 0.0
                and float(ml.group(1)) >= 0.02):
            # 物理教师跑了但未过判据（无 weld 回退）——如实标失败，
            # 不再默认为"运动学"掩盖
            info["mode"] = "grasp-fail"
        out[tid] = info
        print("%-18s %-8s weld=%s fj=%s dz=%s slip=%s push=%s" % (
            tid, info["mode"], info.get("weld", "-"),
            info.get("fj", "-"), info.get("dz", "-"),
            info.get("slip", "-"),
            ("%.3fmm/%s" % (info["push_dist"] * 1000, info["push_touched"]))
            if "push_dist" in info else "-"))
    dst = os.path.join(HERE, "grasp_info_assets.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("->", dst)


if __name__ == "__main__":
    main()
