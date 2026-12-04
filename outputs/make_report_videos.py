# -*- coding: utf-8 -*-
"""报告视频合成（未跟踪）：hero 单条 + A 级合集 + 逐条成功演示导出。

产物 outputs/report_v01.5/video/*.mp4
用法：python outputs/make_report_videos.py            # hero + 合集
      python outputs/make_report_videos.py --batch    # 全部 A 级成功演示 + 成功合集 + 索引页
"""
import json
import os
import sys

import cv2
import h5py
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OUT = os.path.join(PROJ, "outputs", "report_v01.5", "video")
os.makedirs(OUT, exist_ok=True)

FONT = "C:/Windows/Fonts/msyh.ttc"
BAR_H, VIEW_W, VIEW_H, SCALE = 118, 320, 240, 2
W, H = VIEW_W * SCALE * 2, BAR_H + VIEW_H * SCALE
FPS = 30
TIER_ZH = {"A": "A 级高保真（真实到达 + 全程跟踪 + 标签干净）",
           "B": "B 级（钉位辅助搬运，动作标签干净）",
           "C": "C 级（不可用）"}


def fnt(size):
    return ImageFont.truetype(FONT, size)


def demo_path(tid, seed):
    name = f"reachable_{tid}.hdf5" if seed == 0 else f"reachable_{tid}_seed{seed}.hdf5"
    return os.path.join(PROJ, "outputs", "demo_arm_v015", name)


def demo_meta():
    q = json.load(open(os.path.join(PROJ, "outputs", "demo_arm_v015",
                                    "demo_quality.json"), encoding="utf-8"))
    return {(r["id"], r["seed"]): r for r in q["rows"]}


_suite_cache = {}


def seed_tasks(seed):
    if seed not in _suite_cache:
        p = os.path.join(PROJ, "outputs", "task_suite",
                         f"tasks_v01.5_seed{seed}.json")
        with open(p, encoding="utf-8") as fh:
            _suite_cache[seed] = {t["id"]: t for t in json.load(fh)["tasks"]}
    return _suite_cache[seed]


def demo_metrics(tid, seed, r):
    """终点落点偏差（物体最终 xyz vs 目标槽 xyz）+ 抬升幅度。"""
    goal = (seed_tasks(seed).get(tid) or {}).get("goal") or {}
    tgt = goal.get("target_xyz")
    with h5py.File(demo_path(tid, seed), "r") as f:
        ap = np.asarray(f["data/obs/agent_pos"])
    last = ap[-1]
    dxy = float(np.hypot(last[0] - tgt[0], last[1] - tgt[1])) if tgt else float("nan")
    dz = float(abs(last[2] - tgt[2])) if tgt else float("nan")
    lift = float(ap[:, 2].max() - ap[0, 2])
    return {"dxy": dxy, "dz": dz, "lift": lift,
            "appr": r["appr_max"], "legs": r["legs_max"]}


def _compose(bar, view, k=None, n=None):
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:BAR_H] = bar
    canvas[BAR_H:] = view
    if k is not None and n:
        p = int((W - 2) * k / max(1, n - 1))
        canvas[H - 4:H, 0:p] = (46, 125, 50)
    return canvas


def stamp_success(canvas, text):
    img = Image.fromarray(canvas).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = fnt(30)
    tw = d.textlength(text, font=f)
    x0 = (W - tw) / 2 - 26
    y0 = H - 96
    d.rounded_rectangle((x0, y0, x0 + tw + 52, y0 + 56), radius=16,
                        fill=(46, 125, 50, 228))
    d.text(((W - tw) / 2, y0 + 8), text, font=f, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB"))


def make_bar(tid, seed, tier, instr, extra="", tier_short=False):
    img = Image.new("RGB", (W, BAR_H), (24, 29, 33))
    d = ImageDraw.Draw(img)
    tag = f"{tier} 级" if tier_short else TIER_ZH.get(tier, tier)
    left = f"{tid} · seed {seed} · {tag}"
    if extra:
        left += f" · {extra}"
    d.text((16, 8), left, font=fnt(24), fill=(255, 255, 255))
    d.text((16, 44), instr, font=fnt(17), fill=(176, 190, 197))
    for x, cap in ((16, "主视角 primary"), (VIEW_W * SCALE + 16, "腕部视角 wrist1")):
        d.rectangle((x - 6, BAR_H - 30, x + 168, BAR_H - 6), fill=(0, 0, 0))
        d.text((x, BAR_H - 28), cap, font=fnt(16), fill=(255, 255, 255))
    return np.asarray(img)


def frames_for(tid, seed):
    with h5py.File(demo_path(tid, seed), "r") as f:
        imgs = np.asarray(f["data"]["obs/image"])
        wr = np.asarray(f["data"]["obs/image_wrist1"])
        n_act = len(f["data"]["actions_joint"])
        instr = f["data"].attrs.get("language_instruction", "")
        if isinstance(instr, bytes):
            instr = instr.decode("utf-8")
    return imgs, wr, n_act, instr


def clip_frames(imgs, wr, n_act):
    """60 Hz 动作时长 → 30 fps 输出，按时间最近邻取图（RGB）。"""
    n_out = max(1, int(round(n_act / 60.0 * FPS)))
    n_img = len(imgs)
    for k in range(n_out):
        idx = min(n_img - 1, int(k / FPS * 60.0 / n_act * n_img))
        a = cv2.resize(imgs[idx], (VIEW_W * SCALE, VIEW_H * SCALE),
                       interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(wr[idx], (VIEW_W * SCALE, VIEW_H * SCALE),
                       interpolation=cv2.INTER_LINEAR)
        yield np.hstack([a, b])


def open_writer(path):
    return imageio.get_writer(path, fps=FPS, codec="libx264", quality=8,
                              macro_block_size=1, ffmpeg_log_level="error")


def write_video(path, bar, clips, end_card_img=None):
    vw = open_writer(path)
    total = 0
    for imgs, wr, n_act in clips:
        seq = list(clip_frames(imgs, wr, n_act))
        for k, view in enumerate(seq):
            canvas = np.empty((H, W, 3), np.uint8)
            canvas[:BAR_H] = bar
            canvas[BAR_H:] = view
            p = int((W - 2) * k / max(1, len(seq) - 1))
            canvas[H - 4:H, 0:p] = (46, 125, 50)
            vw.append_data(canvas)
            total += 1
    if end_card_img is not None:
        for _ in range(FPS * 5 // 2):
            vw.append_data(end_card_img)
            total += 1
    vw.close()
    return total


def end_card():
    img = Image.new("RGB", (W, H), (18, 22, 26))
    d = ImageDraw.Draw(img)
    lines = [
        ("cell culture lab · v01.5 演示数据", 40, (255, 255, 255), 90),
        ("320 条演示 · 307 well-formed · A 85 / B 53 / C 182", 30, (129, 199, 132), 190),
        ("可入训 113 条（train 86 / val 27）· VLA 接入层就绪", 30, (129, 199, 132), 250),
        ("Isaac Sim 6.1 · RTX 5090 · 2026-12", 22, (144, 164, 174), 400),
    ]
    for text, size, color, y in lines:
        wpx = d.textlength(text, font=fnt(size))
        d.text(((W - wpx) / 2, y), text, font=fnt(size), fill=color)
    return np.asarray(img)


def write_one_demo(path, tid, seed, r, m):
    """单条演示：标题条带实测落点/跟踪指标，结尾冻结 1.4 s 盖成功徽章。"""
    imgs, wr, n_act, instr = frames_for(tid, seed)
    bar = make_bar(tid, seed, r["tier"], instr, tier_short=True,
                   extra="落点 dxy=%.1f mm · dz=%.1f mm · legs=%.0f mm"
                         % (m["dxy"] * 1000, m["dz"] * 1000, m["legs"] * 1000))
    seq = list(clip_frames(imgs, wr, n_act))
    vw = open_writer(path)
    last = None
    for k, view in enumerate(seq):
        last = _compose(bar, view, k, len(seq))
        vw.append_data(last)
    card = stamp_success(last, "√ 任务完成 · 落点 dxy=%.1f mm · dz=%.1f mm"
                               % (m["dxy"] * 1000, m["dz"] * 1000))
    for _ in range(int(1.4 * FPS)):
        vw.append_data(card)
    vw.close()
    return len(seq) + int(1.4 * FPS)


def _manifest_ids():
    mf = json.load(open(os.path.join(PROJ, "outputs", "policy_dataset_v015",
                                     "manifest.json"), encoding="utf-8"))
    return [t["id"] for t in mf["tasks"]]


def run_batch():
    meta = demo_meta()
    ids = _manifest_ids()
    rows = [r for r in meta.values()
            if r["id"] in ids and r["verdict"] == "well-formed" and r["tier"] == "A"]
    rows.sort(key=lambda r: (ids.index(r["id"]), r["seed"]))
    demos_dir = os.path.join(OUT, "demos")
    os.makedirs(demos_dir, exist_ok=True)

    metrics = {}
    for i, r in enumerate(rows):
        tid, seed = r["id"], r["seed"]
        m = demo_metrics(tid, seed, r)
        metrics[(tid, seed)] = m
        fn = f"{tid}_s{seed}.mp4"
        n = write_one_demo(os.path.join(demos_dir, fn), tid, seed, r, m)
        print("[%2d/%d] %-22s frames=%d dxy=%.1fmm dz=%.1fmm legs=%.0fmm"
              % (i + 1, len(rows), fn, n, m["dxy"] * 1000, m["dz"] * 1000,
                 m["legs"] * 1000), flush=True)

    best = {}
    for r in rows:
        m = metrics[(r["id"], r["seed"])]
        score = m["appr"] + m["legs"] + 5 * (m["dxy"] + m["dz"])
        if r["id"] not in best or score < best[r["id"]][0]:
            best[r["id"]] = (score, r, m)
    picks = [best[t] for t in ids if t in best]

    vw = open_writer(os.path.join(OUT, "success_compilation.mp4"))
    total = 0
    for i, (score, r, m) in enumerate(picks):
        tid, seed = r["id"], r["seed"]
        imgs, wr, n_act, instr = frames_for(tid, seed)
        bar = make_bar(tid, seed, r["tier"], instr, tier_short=True,
                       extra="成功案例 %d/%d · 落点 dxy=%.1f mm"
                             % (i + 1, len(picks), m["dxy"] * 1000))
        last = None
        for view in clip_frames(imgs, wr, n_act):
            last = _compose(bar, view)
            vw.append_data(last)
            total += 1
        card = stamp_success(last, "√ 任务完成 · dxy=%.1f mm · dz=%.1f mm"
                                   % (m["dxy"] * 1000, m["dz"] * 1000))
        for _ in range(int(1.0 * FPS)):
            vw.append_data(card)
            total += 1
    dxys = sorted(m["dxy"] * 1000 for _, _, m in picks)
    med = dxys[len(dxys) // 2]
    img = Image.new("RGB", (W, H), (18, 22, 26))
    d = ImageDraw.Draw(img)
    lines = [
        ("成功案例合集 · %d 题各 1 条最佳演示" % len(picks), 40, (255, 255, 255), 100),
        ("全部 A 级 well-formed · 终点落点偏差中位 %.1f mm（最大 %.1f mm）"
         % (med, dxys[-1]), 28, (129, 199, 132), 210),
        ("全部 %d 条 A 级成功演示已逐条导出 → video/demos/" % len(rows),
         26, (176, 190, 197), 280),
        ("标题条与片尾徽章均按数据实测：落点 = 物体终点 xyz vs 目标槽 xyz",
         20, (144, 164, 174), 380),
    ]
    for text, size, color, y in lines:
        wpx = d.textlength(text, font=fnt(size))
        d.text(((W - wpx) / 2, y), text, font=fnt(size), fill=color)
    ec = np.asarray(img)
    for _ in range(FPS * 3):
        vw.append_data(ec)
        total += 1
    vw.close()
    print("success_compilation.mp4 frames=%d dur=%.1fs picks=%d"
          % (total, total / FPS, len(picks)), flush=True)

    write_gallery(ids, rows, metrics, med, dxys[-1])
    print("gallery → video/demos_index.html", flush=True)


def write_gallery(ids, rows, metrics, med, dmax):
    by_task = {}
    for r in rows:
        by_task.setdefault(r["id"], []).append(r)
    secs = []
    for tid in ids:
        rs = by_task.get(tid, [])
        if not rs:
            continue
        cards = []
        for r in rs:
            m = metrics[(r["id"], r["seed"])]
            fn = f"demos/{tid}_s{r['seed']}.mp4"
            cards.append(
                f'<div class="card"><video controls preload="metadata" src="{fn}"></video>'
                f'<div class="cap">{tid} · seed {r["seed"]} ｜ 落点 dxy={m["dxy"]*1000:.1f} mm · '
                f'dz={m["dz"]*1000:.1f} mm ｜ 跟踪 legs={m["legs"]*1000:.0f} mm</div></div>')
        secs.append(f'<h2>{tid}<span class="n">（{len(rs)} 条）</span></h2>'
                    f'<div class="grid">{"".join(cards)}</div>')
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>v01.5 成功演示视频库</title>
<style>
 body {{ font: 15px/1.6 "Microsoft YaHei","PingFang SC",sans-serif;
        background:#f7f9fa; color:#1c2526; margin:0; }}
 .wrap {{ max-width:1200px; margin:0 auto; padding:28px 20px 60px; }}
 h1 {{ font-size:26px; margin:8px 0 4px; }}
 .sub {{ color:#60707a; font-size:14px; margin-bottom:18px; }}
 h2 {{ font-size:19px; margin:34px 0 10px; padding-left:10px;
      border-left:5px solid #1565c0; }}
 h2 .n {{ color:#60707a; font-size:14px; font-weight:400; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr));
         gap:16px; }}
 .card {{ background:#fff; border:1px solid #dde5e8; border-radius:10px;
         padding:8px; }}
 video {{ width:100%; border-radius:6px; background:#000; display:block; }}
 .cap {{ color:#4b5b63; font-size:12.5px; padding:6px 4px 2px; }}
 .top {{ background:#fff; border:1px solid #dde5e8; border-radius:12px;
        padding:14px; margin:12px 0 8px; }}
 .note {{ background:#eef4fb; border-left:4px solid #1565c0; padding:10px 14px;
         border-radius:0 8px 8px 0; color:#2c3e50; font-size:13.5px; }}
</style></head><body><div class="wrap">
<h1>v01.5 成功演示视频库</h1>
<div class="sub">全部 A 级 well-formed 演示逐条导出 · 共 {len(rows)} 条 ·
终点落点偏差中位 {med:.1f} mm（最大 {dmax:.1f} mm）· 2026-12-03</div>
<div class="top">
 <video controls preload="metadata" src="success_compilation.mp4"></video>
 <div class="cap">精选合集：{len(set(r["id"] for r in rows))} 题各 1 条最佳演示，每段结尾有成功徽章</div>
</div>
<div class="note">“落点”= 物体最后一帧世界坐标 vs 任务目标槽坐标（数据实测）；
dxy/dz 为毫米级水平/高度偏差；legs 为搬运段跟踪残差（越小越好）。
所有片段 = 真实到达 + 全程跟踪 + 动作标签干净（A 级且 well-formed）。</div>
{''.join(secs)}
</div></body></html>"""
    with open(os.path.join(OUT, "demos_index.html"), "w", encoding="utf-8") as f:
        f.write(html)


def main():
    if "--batch" in sys.argv[1:]:
        run_batch()
        return

    meta = demo_meta()

    tid, seed = "object_02", 2
    imgs, wr, n_act, instr = frames_for(tid, seed)
    r = meta[(tid, seed)]
    assert r["tier"] == "A" and r["verdict"] == "well-formed", r
    bar = make_bar(tid, seed, r["tier"], instr, extra="hero")
    n = write_video(os.path.join(OUT, "demo_hero.mp4"), bar,
                    [(imgs, wr, n_act)])
    print("demo_hero.mp4 frames=", n, "dur=%.1fs" % (n / FPS))

    clips = [("spatial_04", 0), ("spatial_07", 5), ("object_05", 9),
             ("goal_08", 0), ("spatial_03", 3), ("goal_07", 2)]
    seq, bar = [], None
    for i, (tid, seed) in enumerate(clips):
        r = meta[(tid, seed)]
        assert r["tier"] == "A" and r["verdict"] == "well-formed", (tid, seed, r)
        imgs, wr, n_act, instr = frames_for(tid, seed)
        seq.append((imgs, wr, n_act, tid, seed, instr))
        print("clip", i + 1, tid, "seed", seed, "frames", n_act, "imgs", len(imgs))
    vw = open_writer(os.path.join(OUT, "demo_montage.mp4"))
    total = 0
    for i, (imgs, wr, n_act, tid, seed, instr) in enumerate(seq):
        r = meta[(tid, seed)]
        bar = make_bar(tid, seed, r["tier"], instr,
                       extra=f"合集 {i + 1}/{len(seq)}")
        for view in clip_frames(imgs, wr, n_act):
            canvas = np.empty((H, W, 3), np.uint8)
            canvas[:BAR_H] = bar
            canvas[BAR_H:] = view
            vw.append_data(canvas)
            total += 1
    ec = end_card()
    for _ in range(FPS * 5 // 2):
        vw.append_data(ec)
        total += 1
    vw.close()
    print("demo_montage.mp4 frames=", total, "dur=%.1fs" % (total / FPS))


if __name__ == "__main__":
    main()
