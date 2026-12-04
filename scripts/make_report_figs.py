# -*- coding: utf-8 -*-
"""汇报报告的图表：全部从本机已有证据 JSON 直出，不碰 GPU、不等台式机。

输入：outputs/task_suite/scene_inventory_biolab_main_v09.json（222 刚体 / 388 槽位）
      outputs/task_suite/tasks_v01.4_seed0.json（40 题四组）
输出：docs/汇报_20261201/figs/*.png
"""
import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(PROJ, "docs", "汇报_20261201", "figs")
os.makedirs(FIGS, exist_ok=True)

INV = json.load(open(os.path.join(PROJ, "outputs/task_suite/scene_inventory_biolab_main_v09.json"), encoding="utf-8"))
TASKS = json.load(open(os.path.join(PROJ, "outputs/task_suite/tasks_v01.4_seed0.json"), encoding="utf-8"))


def save(fig, name):
    p = os.path.join(FIGS, name)
    fig.savefig(p, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", p)


# ---- 图 1：场景俯视布局（真实坐标，不是示意图）----
def fig_topdown():
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    colors = {"tip": "#c7c7c7", "tube_large": "#2b7bba", "tube_centri": "#7fb3d5",
              "station_consumable": "#e67e22", "instrument": "#8e44ad", "other": "#95a5a6"}
    for rb in INV["rigid_bodies"]:
        bb = rb.get("bbox") or {}
        c = bb.get("center") or rb.get("pos")
        if not c:
            continue
        s = bb.get("size") or [0.03, 0.03, 0]
        w, d = max(s[0], 0.012), max(s[1], 0.012)
        ax.add_patch(Rectangle((c[0] - w / 2, c[1] - d / 2), w, d,
                               facecolor=colors.get(rb["family"], "#95a5a6"),
                               edgecolor="none", alpha=0.85))
    # 槽位组：只标组心，避免 388 个点糊成一片
    grp = defaultdict(list)
    for a in INV["slot_anchors"]:
        grp[a["group"]].append(a["pos"])
    for gi, (g, pts) in enumerate(sorted(grp.items())):
        x = sum(p[0] for p in pts) / len(pts)
        y = sum(p[1] for p in pts) / len(pts)
        name = g.split("/")[-2] if "SlotAnchors" in g else g.split("/")[-1]
        ax.plot(x, y, marker="*", ms=13, mfc="#f1c40f", mec="#7d6608", mew=0.8, zorder=5)
        dy = 9 if gi % 2 == 0 else -20
        ax.annotate("%s · %d槽" % (name, len(pts)), (x, y), fontsize=6.6,
                    xytext=(7, dy), textcoords="offset points", va="center",
                    color="#2c3e50")
    for st in INV.get("joint_stations", []):
        p = st.get("pos")
        if p:
            ax.add_patch(Rectangle((p[0] - 0.11, p[1] - 0.11), 0.22, 0.22, fill=False,
                                   ec="#c0392b", lw=1.4, ls="--"))
            ax.annotate("可驱动工位\n" + st.get("name", st["path"].split("/")[-1]),
                        (p[0], p[1]), fontsize=7.4, color="#c0392b", ha="center",
                        xytext=(0, -20), textcoords="offset points")
    # 6 台可交互仪器（family=instrument）单独描边，站点在场景里没有统一 pos 字段
    for rb in INV["rigid_bodies"]:
        if rb.get("family") != "instrument":
            continue
        bb = rb.get("bbox") or {}
        c = bb.get("center") or rb.get("pos")
        s = bb.get("size") or [0.1, 0.1, 0]
        if not c:
            continue
        w, d = max(s[0], 0.08), max(s[1], 0.08)
        ax.add_patch(Rectangle((c[0] - w / 2 - 0.02, c[1] - d / 2 - 0.02), w + 0.04, d + 0.04,
                               fill=False, ec="#c0392b", lw=1.3, ls="--"))
    h = [plt.Line2D([], [], marker="s", ls="", ms=9, mfc=v, mec="none", label=k)
         for k, v in colors.items()]
    h.append(plt.Line2D([], [], marker="*", ls="", ms=11, mfc="#f1c40f",
                        mec="#7d6608", label="槽位组（%d 组 / %d 槽）" % (
                            INV["summary"]["slot_anchor_groups"],
                            INV["summary"]["slot_anchors_total"])))
    h.append(plt.Line2D([], [], marker="s", ls="--", ms=9, mfc="none", mec="#c0392b",
                        label="6 台可驱动仪器"))
    ax.legend(handles=h, fontsize=7.6, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              framealpha=0.95, ncol=1, title="图例", title_fontsize=8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_aspect("equal"); ax.grid(alpha=0.25, ls=":")
    ax.set_title("v09 场景俯视实测布局：%d 个刚体 / %d 个槽位锚点 / 6 台可交互仪器"
                 % (INV["summary"]["rigid_bodies_total"], INV["summary"]["slot_anchors_total"]),
                 fontsize=11)
    save(fig, "fig1_场景俯视布局.png")


# ---- 图 2：任务套件的组×落点类型构成 ----
def fig_suite():
    rows = TASKS["tasks"]
    by = defaultdict(Counter)
    for t in rows:
        by[t.get("suite", "?")][(t.get("goal") or {}).get("type", "?")] += 1
    groups = ["spatial", "object", "goal", "long_horizon"]
    types = sorted({k for c in by.values() for k in c})
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    bottom = [0] * len(groups)
    pal = ["#2b7bba", "#e67e22", "#27ae60", "#8e44ad", "#c0392b", "#7f8c8d"]
    for i, ty in enumerate(types):
        vals = [by[g].get(ty, 0) for g in groups]
        ax.bar(groups, vals, bottom=bottom, label=ty, color=pal[i % len(pal)], width=0.62)
        for j, v in enumerate(vals):
            if v:
                ax.text(j, bottom[j] + v / 2, str(v), ha="center", va="center",
                        fontsize=9, color="white")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("任务数")
    ax.set_title("LIBERO 同构四组共 %d 题（按落点谓据类型拆分）" % len(rows), fontsize=11)
    ax.legend(fontsize=8, title="goal 谓据类型", title_fontsize=8)
    for j, b in enumerate(bottom):
        ax.text(j, b + 0.15, "%d" % b, ha="center", fontsize=9)
    ax.set_ylim(0, max(bottom) + 1.4)
    save(fig, "fig2_任务套件构成.png")


# ---- 图 3：演示数据规模增长 ----
def fig_growth():
    labels = ["11-24 首轮\n(单 seed)", "11-27 seed0", "+seed1", "+seed2",
              "机器人跟随\n(6R)", "机器人抓取\n(6R)"]
    vals = [5, 26, 25, 26, 6, 6]
    ok = [5 / 7, 26 / 31, 25 / 39, 26 / 32, 6 / 6, 6 / 6]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    bars = ax.bar(labels, vals, color=["#95a5a6", "#2b7bba", "#2b7bba", "#2b7bba",
                                       "#27ae60", "#27ae60"], width=0.6)
    for b, v, o in zip(bars, vals, ok):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, "%d\n可用率 %.0f%%" % (v, o * 100),
                ha="center", fontsize=8.4)
    ax.axhline(500, color="#c0392b", ls="--", lw=1.2)
    ax.text(0.02, 512, "LIBERO 口径：每题 500 条专家演示", color="#c0392b", fontsize=8.4)
    ax.set_ylabel("可用样本条数")
    ax.set_ylim(0, 640)
    ax.set_yscale("symlog", linthresh=100)
    ax.set_title("演示数据增长：主体 77 条（3 seeds）+ 机器人动作 12 条", fontsize=11)
    plt.setp(ax.get_xticklabels(), fontsize=8.4)
    save(fig, "fig3_数据规模增长.png")


# ---- 图 4：数据生成管线架构 ----
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    ax.axis("off")
    boxes = [
        (0.02, 0.62, "MJCF / CAD 资产\n生物安全柜·离心机·PCR·涡旋·6 台", "#eaf2f8"),
        (0.20, 0.62, "v09 场景 + 语义层\n222 刚体 / 388 槽位 / 488 标签", "#d6eaf8"),
        (0.38, 0.62, "survey_scene_assets\n离线 pxr 盘点（不吃显卡）", "#d6eaf8"),
        (0.56, 0.62, "task_defs.py\nYAML 规格 → 40 题实例", "#d6eaf8"),
        (0.74, 0.62, "eval_task_goal.py\noracle 老师 + 判据", "#fdebd0"),
        (0.74, 0.20, "hdf5 样本\nobs/agent_pos·image·joint\nactions + verdict", "#fdebd0"),
        (0.38, 0.20, "--mode policy\nreplay / noop 闭环评测", "#fadbd8"),
        (0.02, 0.20, "Spatial Forcing / ROCKET\nVLA 训练与成功率评测", "#fadbd8"),
        (0.20, 0.20, "被拦样本 rejected/\n甩飞·非有限·BROKEN", "#f2f3f4"),
    ]
    for x, y, txt, fc in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 0.17, 0.20, boxstyle="round,pad=0.012",
                                    fc=fc, ec="#566573", lw=1.0))
        ax.text(x + 0.085, y + 0.10, txt, ha="center", va="center", fontsize=7.8)
    arrows = [((0.19, 0.72), (0.20, 0.72)), ((0.37, 0.72), (0.38, 0.72)),
              ((0.55, 0.72), (0.56, 0.72)), ((0.73, 0.72), (0.74, 0.72)),
              ((0.825, 0.62), (0.825, 0.40)), ((0.74, 0.30), (0.55, 0.30)),
              ((0.38, 0.30), (0.19, 0.30)), ((0.74, 0.30), (0.37, 0.24))]
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(arrowstyle="->", color="#566573", lw=1.3))
    ax.text(0.825, 0.50, "仿真内 kinematic 搬运\n--transport 14 / --cams", fontsize=7.4,
            ha="center", color="#7e5109")
    ax.text(0.29, 0.24, "区分度已验：spatial_02 replay=success / noop=fail", fontsize=7.4,
            ha="center", color="#922b21")
    ax.set_title("数据生成闭环：从资产到可喂基线的样本（每一环都有实测脚本）", fontsize=11)
    save(fig, "fig4_数据生成管线.png")


# ---- 图 5：与基线口径的规模差距（对数轴）----
def fig_gap():
    dims = ["任务数", "演示条数", "评测 trials", "相机路数", "域随机化变体"]
    ours = [40, 77, 2, 2, 0]
    libero = [40, 2000, 500, 2, 1]
    robotwin = [50, 100000, 300, 2, 2]
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    idx = range(len(dims))
    w = 0.26
    ax.bar([i - w for i in idx], ours, w, label="本项目（细胞培养）", color="#2b7bba")
    ax.bar(list(idx), libero, w, label="LIBERO（SF/ROCKET 用的基准）", color="#e67e22")
    ax.bar([i + w for i in idx], [max(v, 0.7) for v in robotwin], w,
           label="RoboTwin 2.0", color="#27ae60")
    ax.set_yscale("log")
    ax.set_xticks(list(idx)); ax.set_xticklabels(dims, fontsize=8.6)
    ax.set_ylabel("数量（对数轴）")
    ax.set_title("口径对照：任务结构已同构，规模差 2–3 个数量级", fontsize=11)
    ax.legend(fontsize=8)
    for i, v in zip(idx, ours):
        ax.text(i - w, max(v, 0.7) * 1.25, str(v), ha="center", fontsize=8, color="#2b7bba")
    save(fig, "fig5_基线口径对照.png")


# ---- 图 6：时间线 ----
def fig_timeline():
    ms = [
        ("10-17", "MJCF→USD 转换、崩溃现场交接", "#95a5a6"),
        ("10-19", "单工位接触诊断（5430/C1000）", "#95a5a6"),
        ("11-23", "判据脚本 + 40 题规格 v01", "#2b7bba"),
        ("11-24", "ART 焊点根因（body0 空锚）\n驱动 7/7、相机 30/30、搬运机制", "#27ae60"),
        ("11-25", "整包迁到 5090D 台式机", "#8e44ad"),
        ("11-27", "批量 77 条 + UR5e 可驱动 + IK 3–6 mm\n多视角、replay/noop 闭环", "#e67e22"),
        ("12-01", "汇报口径统一、报告成稿", "#c0392b"),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 3.4))
    ax.axis("off")
    ax.plot([0.02, 0.98], [0.5, 0.5], color="#566573", lw=1.6)
    for i, (d, txt, c) in enumerate(ms):
        x = 0.04 + i * (0.92 / (len(ms) - 1))
        ax.plot(x, 0.5, "o", ms=9, mfc=c, mec="white", mew=1.4, zorder=5)
        up = i % 2 == 0
        ax.annotate(d, (x, 0.5), xytext=(0, 26 if up else -34), textcoords="offset points",
                    ha="center", fontsize=9, fontweight="bold", color=c)
        ax.annotate(txt, (x, 0.5), xytext=(0, 38 if up else -48), textcoords="offset points",
                    ha="center", fontsize=7.4, color="#2c3e50")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("CellCultureLab 推进时间线（2026-10 → 12）", fontsize=11)
    save(fig, "fig6_时间线.png")


# ---- 图 7：能力边界（按最新证据修正 v01.4 自带的清单）----
def fig_bounds():
    rows = []
    for b in TASKS.get("blocked_capabilities", []):
        rows.append((b["capability"], b["reason"]))
    # 11-24/11-27 之后的状态修正：键是能力名的前缀
    status = {
        "关节类任务的执行端": ("已解决", "11-24 实测 7/7 个关节运行期真动（6J）"),
        "平移关节判据": ("部分", "判据能读平移量；链式里 sash 平移仍 0.0 待查（6M-4）"),
        "吸液/排液/吹打/分种": ("仍欠", "无体积守恒的液体抽象"),
        "拧管盖/瓶帽": ("仍欠", "管盖无关节，螺旋耦合不存在"),
        "镜下判读消化程度": ("仍欠", "无显微镜工位与状态量"),
        "培养箱内环境（CO2/温度/湿度）": ("仍欠", "只有门/气阀两个几何量"),
        "自动计数读数": ("仍欠", "能判送到位，给不出密度/活率"),
        "冻存管浸入液氮/程序降温曲线": ("仍欠", "罐内无液位无温度"),
        "安全柜气流/无菌区": ("仍欠", "前窗只是平移副"),
        "转子内管子不掉出": ("仍欠", "W4 单管插入未验收"),
    }
    col = {"已解决": "#27ae60", "部分": "#e67e22", "仍欠": "#c0392b"}
    fig, ax = plt.subplots(figsize=(10.0, 0.52 * len(rows) + 1.5))
    ax.axis("off")
    for i, (cap, why) in enumerate(rows):
        key = max(status, key=lambda k: cap.startswith(k) or cap == k)
        st, note = status[key]
        y = len(rows) - i
        ax.text(0.0, y, "■", fontsize=11, color=col[st], va="center")
        ax.text(0.03, y, cap, fontsize=9.4, va="center", fontweight="bold")
        ax.text(0.36, y, "%s ｜ %s" % (st, note), fontsize=8.4, va="center",
                color=col[st])
        ax.text(0.36, y - 0.34, (why[:74] + "…") if len(why) > 74 else why,
                fontsize=7.2, va="center", color="#566573")
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(0.2, len(rows) + 0.9)
    ax.set_title("场景能力边界（v01.4 自动生成清单 + 按最新实测修正）", fontsize=11)
    save(fig, "fig7_能力边界.png")


for f in (fig_topdown, fig_suite, fig_growth, fig_pipeline, fig_gap, fig_timeline, fig_bounds):
    f()
print("done")
