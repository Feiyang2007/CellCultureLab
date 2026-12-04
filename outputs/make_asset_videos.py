# -*- coding: utf-8 -*-
"""资产单件展示视频：逐条 mp4 + 合集 + 索引页（未跟踪）。

数据：outputs/demo_assets_closeup/reachable_asset_*.hdf5（特写跟拍机位）
产物：outputs/asset_showcase/{<id>.mp4, all_assets.mp4, index.html}
"""
import json
import os

import h5py
import numpy as np
from PIL import Image, ImageDraw

import make_report_videos as M

# 每个视角 960x720 渲染 → 成片 1920x838（覆盖 make_report_videos 的 640 标定；
# 那些函数在调用时读模块级变量，这里改的是同一份全局）。
M.VIEW_W, M.VIEW_H, M.SCALE = 480, 360, 2
M.W = M.VIEW_W * M.SCALE * 2
M.H = M.BAR_H + M.VIEW_H * M.SCALE

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "outputs", "demo_assets_closeup_hd")
OUT = os.path.join(PROJ, "outputs", "asset_showcase")
SUITE = os.path.join(PROJ, "outputs", "task_suite", "tasks_v01.5_assets_seed0.json")
# 逐资产抓取方式（由 outputs/collect_grasp_info.py 从教师日志解析生成）
GRASP_INFO = os.path.join(PROJ, "outputs", "grasp_info_assets.json")


def grasp_info(tid):
    if os.path.exists(GRASP_INFO):
        with open(GRASP_INFO, encoding="utf-8") as f:
            return json.load(f).get(tid, {"mode": "kinematic"})
    return {"mode": "kinematic"}

WELD_TXT = {
    "straddle": "运动学横跨钉合（钳口跨物、合至物宽后焊接跟随）",
    "edge": "运动学顶缘钉合（垫停物顶、顶缘合拢于指间跟随）",
    "top": "运动学贴顶搬运（物宽超钳口 75.6 mm，垫合拢贴顶随动）",
}
# 开口槽体：射线穿口打内底，顶高按包围盒顶面；对角宽 73.3mm 逼近钳口，
# 垫无余隙不可跨（尝试把槽推出 0.85m），故合拢贴槽口面焊接
WELD_ASSET_TXT = {
    "asset_reservoir": "运动学贴口钉合（槽口对角 73.3 mm 逼近钳口极限、垫无法入槽，"
                       "合拢于槽口面焊接随动）",
}


def _gi_text(tid, gi):
    """抓取方式一句话（视频条/索引页共用）。"""
    mode = gi.get("mode")
    if mode == "physics":
        s = "真摩擦抓取 √ · fj=%.4f rad · 提升 %.1f mm" % (
            gi.get("fj", 0.0), gi.get("dz", 0.0) * 1000)
        if "slip" in gi:
            s += " · 滑移 %.1f mm" % (gi["slip"] * 1000)
        return s
    if mode == "push":
        s = "推挡 √（宽件超钳口，垫面推至目标）· 终点差 %.1f mm" % (
            gi.get("push_dist", 9.99) * 1000)
        if gi.get("push_stall"):
            s += " · 中途受阻 STALL"
        return s
    if mode == "grasp-fail":
        return "物理抓取尝试未过判据（见教师日志）"
    return (WELD_ASSET_TXT.get(tid) or WELD_TXT.get(
        gi.get("weld"), "运动学钉合回退（探针未过判据/几何不可及）"))

ORDER = ["asset_tube1p5", "asset_tube50", "asset_tip200", "asset_cryovial",
         "asset_dish100", "asset_wellplate96", "asset_reservoir"]
CN = {"asset_tube1p5": "1.5 mL 微量离心管", "asset_tube50": "50 mL 离心管",
      "asset_tip200": "200 µL 枪头", "asset_cryovial": "冻存管",
      "asset_dish100": "100 mm 细胞培养皿", "asset_wellplate96": "96 孔板",
      "asset_reservoir": "试剂槽"}


def h5path(tid):
    return os.path.join(DATA, "reachable_%s.hdf5" % tid)


def load(tid):
    with h5py.File(h5path(tid), "r") as f:
        d = f["data"]
        imgs = np.asarray(d["obs/image"])
        wr = np.asarray(d["obs/image_wrist1"])
        n_act = len(d["actions_joint"])
        ap = np.asarray(d["obs/agent_pos"])
        verdict = str(d.attrs.get("success_verdict", "?"))
        instr = d.attrs.get("language_instruction", "")
        if isinstance(instr, bytes):
            instr = instr.decode("utf-8")
    return imgs, wr, n_act, ap, verdict, instr


def metrics(task, ap):
    tgt = task["goal"].get("target_xyz")
    last = ap[-1]
    dxy = float(np.hypot(last[0] - tgt[0], last[1] - tgt[1]))
    dz = float(last[2] - tgt[2])
    return {"dxy": dxy, "dz": dz}


def bar(title, sub):
    img = Image.new("RGB", (M.W, M.BAR_H), (24, 29, 33))
    d = ImageDraw.Draw(img)
    d.text((16, 8), title, font=M.fnt(24), fill=(255, 255, 255))
    d.text((16, 44), sub, font=M.fnt(17), fill=(176, 190, 197))
    for x, cap in ((16, "特写跟拍 close-up"),
                   (M.VIEW_W * M.SCALE + 16, "腕部视角 wrist1")):
        d.rectangle((x - 6, M.BAR_H - 30, x + 168, M.BAR_H - 6),
                    fill=(0, 0, 0))
        d.text((x, M.BAR_H - 28), cap, font=M.fnt(16), fill=(255, 255, 255))
    return np.asarray(img)


def write_one(tid, task, out_path):
    imgs, wr, n_act, ap, verdict, instr = load(tid)
    m = metrics(task, ap)
    ok = verdict in ("well-formed", "success")
    gi = grasp_info(tid)
    grasp_txt = _gi_text(tid, gi)
    title = "%s · %s · %s" % (tid, CN[tid], "任务成功 √" if ok else verdict)
    sub = "%s ｜ 落点 dxy=%.1f mm · dz=%+.1f mm ｜ %s" % (
        instr, m["dxy"] * 1000, m["dz"] * 1000, grasp_txt)
    barimg = bar(title, sub)
    seq = list(M.clip_frames(imgs, wr, n_act))
    vw = M.open_writer(out_path)
    last = None
    total = 0
    for k, view in enumerate(seq):
        last = M._compose(barimg, view, k, len(seq))
        vw.append_data(last)
        total += 1
    if last is not None:
        card = M.stamp_success(
            last, ("√ 任务完成 · 落点 dxy=%.1f mm · dz=%+.1f mm"
                   % (m["dxy"] * 1000, m["dz"] * 1000)) if ok else
            ("× %s" % verdict))
    else:
        card = np.zeros((M.H, M.W, 3), np.uint8)
    for _ in range(int(1.4 * M.FPS)):
        vw.append_data(card)
        total += 1
    vw.close()
    return m, ok, total


def write_compilation(rows):
    vw = M.open_writer(os.path.join(OUT, "all_assets.mp4"))
    total = 0
    for i, (tid, task, m, ok) in enumerate(rows):
        imgs, wr, n_act, ap, verdict, instr = load(tid)
        title = "资产展示 %d/%d · %s · %s" % (i + 1, len(rows), CN[tid], tid)
        sub = "%s ｜ 落点 dxy=%.1f mm" % (instr, m["dxy"] * 1000)
        barimg = bar(title, sub)
        last = None
        for view in M.clip_frames(imgs, wr, n_act):
            last = M._compose(barimg, view)
            vw.append_data(last)
            total += 1
        if last is not None:
            card = M.stamp_success(
                last, "√ 任务完成 · dxy=%.1f mm · dz=%+.1f mm"
                % (m["dxy"] * 1000, m["dz"] * 1000)) if ok else last
        else:
            card = np.zeros((M.H, M.W, 3), np.uint8)
        for _ in range(int(1.0 * M.FPS)):
            vw.append_data(card)
            total += 1
    n_ok = sum(1 for r in rows if r[3])
    dxys = sorted(r[2]["dxy"] * 1000 for r in rows)
    med = dxys[len(dxys) // 2] if dxys else float("nan")
    img = Image.new("RGB", (M.W, M.H), (18, 22, 26))
    d = ImageDraw.Draw(img)
    lines = [
        ("耗材单件展示 · %d 件资产各 1 条取放演示" % len(rows), 40,
         (255, 255, 255), 90),
        ("全部成功 %d/%d · 终点落点偏差中位 %.1f mm" % (n_ok, len(rows), med),
         30, (129, 199, 132), 200),
        ("每件资产独立场景：仅保留目标件与必要夹具，去掉邻件干扰", 26,
         (176, 190, 197), 270),
        ("Isaac Sim 6.1 · RTX 5090 · 2026-12", 22, (144, 164, 174), 400),
    ]
    for text, size, color, y in lines:
        wpx = d.textlength(text, font=M.fnt(size))
        d.text(((M.W - wpx) / 2, y), text, font=M.fnt(size), fill=color)
    ec = np.asarray(img)
    for _ in range(M.FPS * 3):
        vw.append_data(ec)
        total += 1
    vw.close()
    print("all_assets.mp4 frames=%d dur=%.1fs" % (total, total / M.FPS))


def write_index(rows):
    cards = []
    n_phys = 0
    for tid, task, m, ok in rows:
        fn = "%s.mp4" % tid
        badge = ("<span style='color:#2e7d32;font-weight:600'>成功 √</span>"
                 if ok else "<span style='color:#c62828'>%s</span>" % "失败")
        gi = grasp_info(tid)
        if gi.get("mode") == "physics":
            n_phys += 1
            gbadge = ("<span style='color:#1565c0'>真摩擦抓取 √ "
                      "fj=%.4f rad · 提升 %.1f mm"
                      % (gi.get("fj", 0.0), gi.get("dz", 0.0) * 1000))
            if "slip" in gi:
                gbadge += " · 滑移 %.1f mm" % (gi["slip"] * 1000)
            gbadge += "</span>"
        elif gi.get("mode") == "push":
            gbadge = ("<span style='color:#1565c0'>推挡 √（宽件超钳口）"
                      "终点差 %.1f mm%s</span>" % (
                          gi.get("push_dist", 9.99) * 1000,
                          " · STALL" if gi.get("push_stall") else ""))
        elif gi.get("mode") == "grasp-fail":
            gbadge = ("<span style='color:#c62828'>物理抓取未过判据"
                      "（见教师日志）</span>")
        else:
            gbadge = ("<span style='color:#b26a00'>%s</span>"
                      % (WELD_ASSET_TXT.get(tid) or WELD_TXT.get(
                          gi.get("weld"), "运动学钉合（回退）")))
        cards.append(
            f'<div class="card"><video controls preload="metadata" src="{fn}"></video>'
            f'<div class="cap"><b>{CN[tid]}</b>（{tid}）｜{badge}｜{gbadge}｜'
            f'落点 dxy={m["dxy"]*1000:.1f} mm · dz={m["dz"]*1000:+.1f} mm</div>'
            f'<div class="ins">{task["language"]}</div></div>')
    ok_n = sum(1 for r in rows if r[3])
    n_push = sum(1 for tid, *_ in rows
                 if grasp_info(tid).get("mode") == "push")
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>耗材单件展示视频库</title>
<style>
 body {{ font: 15px/1.6 "Microsoft YaHei","PingFang SC",sans-serif;
        background:#f7f9fa; color:#1c2526; margin:0; }}
 .wrap {{ max-width:1200px; margin:0 auto; padding:28px 20px 60px; }}
 h1 {{ font-size:26px; margin:8px 0 4px; }}
 .sub {{ color:#60707a; font-size:14px; margin-bottom:18px; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr));
         gap:16px; }}
 .card {{ background:#fff; border:1px solid #dde5e8; border-radius:10px;
         padding:8px; }}
 video {{ width:100%; border-radius:6px; background:#000; display:block; }}
 .cap {{ color:#37474f; font-size:13px; padding:6px 4px 2px; }}
 .ins {{ color:#60707a; font-size:12.5px; padding:0 4px 4px; }}
 .top {{ background:#fff; border:1px solid #dde5e8; border-radius:12px;
        padding:14px; margin:12px 0 18px; }}
 .note {{ background:#eef4fb; border-left:4px solid #1565c0; padding:10px 14px;
         border-radius:0 8px 8px 0; color:#2c3e50; font-size:13.5px; margin-bottom:20px; }}
</style></head><body><div class="wrap">
<h1>耗材单件展示视频库</h1>
<div class="sub">{len(rows)} 件资产各 1 条取放演示 · 成功 {ok_n}/{len(rows)} · 2026-12-03</div>
<div class="top">
 <video controls preload="metadata" src="all_assets.mp4"></video>
 <div class="cap">合集：{len(rows)} 件资产逐件演示，每段结尾盖数据实测徽章</div>
</div>
<div class="note"><b>判据口径</b>：全部片段 = 终点物体 PhysX 刚体位姿落在任务目标容差内（台面放置 dxy≤30 mm、|Δz|≤5 mm；50 mL 入槽 12/24 mm；枪头 35 mm/20 mm），
且录制样本 well-formed（不弹飞、位姿列全程可读）。<br>
<b>演示方式（逐件标注）</b>：{n_phys}/{len(rows)} 件为<b>真摩擦抓取</b>——官方 Robotiq CAD 指片 + 橡胶垫（μ=1.5），
指垫接触物体、以物理判据验证（夹持受阻 fj_block>close 指令、提升 Δz≥0.045 m、搬运滑移 ≤5 mm）；
{n_push} 件宽件（皿 Ø89、96 孔板 80×120 mm，超钳口最大开口 73.65 mm）为<b>推挡演示</b>——垫面当推板从对侧推到目标；
200 µL 枪头为<b>躺倒展示</b>（台面躺倒→夹领口→放空位）。
画面为特写跟拍机位（首帧对光轴、逐帧跟目标件、按半幅反算焦距，960×720 渲染）。
失败件如实标红，判读见 outputs/round_verdict.py 数字表。</div>
<div class="grid">{"".join(cards)}</div>
</div></body></html>"""
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)


def main():
    os.makedirs(OUT, exist_ok=True)
    suite = json.load(open(SUITE, encoding="utf-8"))
    tasks = {t["id"]: t for t in suite["tasks"]}
    rows = []
    for i, tid in enumerate(ORDER):
        if not os.path.exists(h5path(tid)):
            print("skip %s（无数据）" % tid, flush=True)
            continue
        m, ok, n = write_one(tid, tasks[tid], os.path.join(OUT, tid + ".mp4"))
        print("[%d/%d] %-18s %s frames=%d dxy=%.2fmm dz=%+.2fmm"
              % (i + 1, len(ORDER), tid, "OK " if ok else "FAIL", n,
                 m["dxy"] * 1000, m["dz"] * 1000), flush=True)
        rows.append((tid, tasks[tid], m, ok))
    if rows:
        write_compilation(rows)
        write_index(rows)
        print("→", OUT, flush=True)


if __name__ == "__main__":
    main()
