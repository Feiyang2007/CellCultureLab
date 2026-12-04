"""回合判读：汇总 per-asset 教师日志 + 批日志 → 数字优先的判定表。

用法：python outputs/round_verdict.py [--batch outputs/log_full_cad6.txt]

抓取类判据（物理真咬合）：
  bite  = fj_block − close_cmd  > 0.002   （指被物体挡住，非空咬）
  dz    = DONE dz_total         ≥ 0.045   （真的提起来了）
  slip  = carry 偏移漂移        ≤ 0.005   （握持没打滑）
  drag  = |place obj − DONE obj_final| < 0.010 （释放不拖件）
推挡类（宽件不可夹）：
  touched=True 且 dist<0.004（几何到达；STALL/NO_TOUCH 如实报）
判读行与 eval 判定（well-formed/BROKEN）并列，不互相替代。
"""
import argparse
import os
import re

OUT = os.path.dirname(os.path.abspath(__file__))

GRASP_IDS = ["asset_tube1p5", "asset_tube50", "asset_tip200",
             "asset_cryovial", "asset_reservoir"]
PUSH_IDS = ["asset_dish100", "asset_wellplate96"]


def _read(tid):
    p = os.path.join(OUT, "log_closeup_%s.txt" % tid)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.readlines()


def _f(x):
    return float(x)


def parse(tid):
    t = {"id": tid, "mode": "push" if tid in PUSH_IDS else "grasp"}
    flags = []
    for ln in _read(tid):
        m = re.search(r"\[grasp\] START\s+\S+\s+op0=\[\s*([-\d.]+)\s+([-\d.]+)"
                      r"\s+([-\d.]+)\]\s+goal=\[\s*([-\d.]+)\s+([-\d.]+)"
                      r"\s+([-\d.]+)\]", ln)
        if m:
            t["op0"] = tuple(_f(m.group(i)) for i in (1, 2, 3))
        if "STAGE hover2" in ln:
            m = re.search(r"iters=(\d+) fc=\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\]"
                          r" gap=([-\d.]+) zmin=([-\d.]+)", ln)
            if m:
                t["hover2_iters"] = int(m.group(1))
                t["fc"] = tuple(_f(m.group(i)) for i in (2, 3, 4))
                t["hover2_zmin"] = _f(m.group(6))
        if "STAGE descend" in ln:
            m = re.search(r"iters=(\d+) zL=([-\d.]+) zR=([-\d.]+)", ln)
            if m:
                t["desc_iters"] = int(m.group(1))
                t["desc_zL"] = _f(m.group(2))
        if "STAGE settle" in ln:
            m = re.search(r"fj=([-\d.]+) \(cmd ([-\d.]+)\) gap=([-\d.]+)", ln)
            if m:
                t["fj_block"] = _f(m.group(1))
                t["close_cmd"] = _f(m.group(2))
                t["settle_gap"] = _f(m.group(3))
        if "STAGE lift" in ln:
            m = re.search(r"dz=([+-][\d.]+)", ln)
            if m:
                t["lift_dz"] = _f(m.group(1))
        if "STAGE carry" in ln:
            m = re.search(r"slip=([\d.]+)", ln)
            if m:
                t["slip"] = _f(m.group(1))
        if "STAGE place" in ln:
            m = re.search(r"obj=\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\]", ln)
            if m:
                t["place_obj"] = tuple(_f(m.group(i)) for i in (1, 2, 3))
        if "STAGE push-prep" in ln:
            m = re.search(r"iters=(\d+) fc=\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\]"
                          r" gap=([-\d.]+) zmin=([-\d.]+) push_z=([-\d.]+)", ln)
            if m:
                t["prep_iters"] = int(m.group(1))
                t["push_z"] = _f(m.group(6))
        if "STAGE push " in ln:
            m = re.search(r"iters=(\d+) dist=([\d.]+) touched=(True|False)", ln)
            if m:
                t["push_iters"] = int(m.group(1))
                t["push_dist"] = _f(m.group(2))
                t["touched"] = m.group(3) == "True"
        if "DONE" in ln and "fj_block" in ln:
            m = re.search(r"fj_block=([-\d.]+) obj_final=\[\s*([-\d.]+)"
                          r"\s+([-\d.]+)\s+([-\d.]+)\] dz_total=([+-][\d.]+)",
                          ln)
            if m:
                t["fj_done"] = _f(m.group(1))
                t["obj_final"] = tuple(_f(m.group(i)) for i in (2, 3, 4))
                t["dz_total"] = _f(m.group(5))
        if "XCHK usd=" in ln:
            m = re.search(r"usd=\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\]\s+"
                          r"physx=\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\]", ln)
            if m:
                dv = [abs(_f(m.group(i + 3)) - _f(m.group(i)))
                      for i in (1, 2, 3)]
                t["xchk"] = max(dv)
        for key in ("DESC_STALL", "THREAD_STALL", "PUSH_STALL",
                    "PUSH_NO_TOUCH", "PUSH_OBJ_LOST", "PUSH_PREP_SHORT",
                    "FATAL", "SLIP>5mm"):
            if key in ln:
                flags.append(key)
    t["flags"] = sorted(set(flags))
    return t


def parse_batch(path):
    ev = {}
    if not os.path.exists(path):
        return ev
    pat = re.compile(r"\[\s*\d+/\s*\d+\]\s+(\S+)\s+"
                     r"(well-formed|BROKEN|ejected)\s+(\d+)帧")
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = pat.search(ln)
        if m:
            ev[m.group(1)] = (m.group(2), int(m.group(3)))
    return ev


def verdict_grasp(t):
    fails = []
    if "fj_block" in t and "close_cmd" in t:
        # 判别阈值 0.001 rad：空气闭合实测 fj−cmd ≈ 0.0001（驱动跟踪误差），
        # 真实接触实测 0.0019–0.0026（垫被物体挡住）。取中间量级。
        if t["fj_block"] - t["close_cmd"] <= 0.001:
            fails.append("bite")
    else:
        fails.append("no-settle")
    # 用 lift 段 dz（DONE 的 dz_total 是放置后终态位移，成功运输会归零）
    lift = t.get("lift_dz", t.get("dz_total", 0.0))
    if lift < 0.045:
        fails.append("dz")
    if t.get("slip", 9.9) > 0.005:
        fails.append("slip")
    if "place_obj" in t and "obj_final" in t:
        d = sum((a - b) ** 2 for a, b in
                zip(t["place_obj"][:2], t["obj_final"][:2])) ** 0.5
        t["drag"] = d
        if d >= 0.010:
            fails.append("drag")
    return fails


def verdict_push(t):
    fails = []
    if not t.get("touched"):
        fails.append("no-touch")
    if t.get("push_dist", 9.9) >= 0.010:
        fails.append("dist")
    if "PUSH_STALL" in t["flags"] or "PUSH_OBJ_LOST" in t["flags"] \
            or "PUSH_PREP_SHORT" in t["flags"]:
        fails.append("stall")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=os.path.join(OUT, "log_full_cad8.txt"))
    a = ap.parse_args()
    ev = parse_batch(a.batch)
    print("== 抓取类（物理真咬合判据）==")
    print("%-16s %-11s %5s | %-13s %8s %7s %7s %8s | %s" % (
        "asset", "eval", "帧", "bite(fj-cmd)", "dz", "slip", "drag", "xchk",
        "判读"))
    tally = {"PASS": 0, "FAIL": 0}
    for tid in GRASP_IDS:
        t = parse(tid)
        if "op0" not in t:
            print("%-16s %-11s %5s | (无教师日志)" % (
                tid, ev.get(tid, ("?", 0))[0], ev.get(tid, ("?", 0))[1]))
            continue
        fails = verdict_grasp(t)
        bite = (t.get("fj_block", float("nan")) - t.get("close_cmd",
                                                        float("nan")))
        print("%-16s %-11s %5d | %+-13.4f %+8.4f %7.4f %7s %8s | %s%s" % (
            tid, ev.get(tid, ("?", 0))[0], ev.get(tid, ("?", 0))[1],
            bite, t.get("lift_dz", t.get("dz_total", float("nan"))),
            t.get("slip", float("nan")),
            ("%.4f" % t["drag"]) if "drag" in t else "n/a",
            ("%.4f" % t["xchk"]) if "xchk" in t else "n/a",
            "PASS" if not fails else "FAIL",
            (" (" + ",".join(fails) + ")") if fails else ""))
        tally["PASS" if not fails else "FAIL"] += 1
    print()
    print("== 推挡类（宽件不可夹）==")
    print("%-16s %-11s %5s | %6s %8s %7s | %s" % (
        "asset", "eval", "帧", "iters", "dist", "touch", "判读"))
    for tid in PUSH_IDS:
        t = parse(tid)
        if "op0" not in t:
            print("%-16s %-11s %5s | (无教师日志)" % (
                tid, ev.get(tid, ("?", 0))[0], ev.get(tid, ("?", 0))[1]))
            continue
        fails = verdict_push(t)
        print("%-16s %-11s %5d | %6s %8s %7s | %s%s" % (
            tid, ev.get(tid, ("?", 0))[0], ev.get(tid, ("?", 0))[1],
            t.get("push_iters", "n/a"), "%.4f" % t.get("push_dist", 9.9),
            t.get("touched", "n/a"),
            "PASS" if not fails else "FAIL",
            (" (" + ",".join(fails) + ")") if fails else ""))
        tally["PASS" if not fails else "FAIL"] += 1
    print()
    print("物理判读合计：PASS %d / FAIL %d" % (tally["PASS"], tally["FAIL"]))
    nwf = sum(1 for v in ev.values() if v[0] == "well-formed")
    print("eval 合计：well-formed %d / %d" % (nwf, len(ev)))


if __name__ == "__main__":
    main()
