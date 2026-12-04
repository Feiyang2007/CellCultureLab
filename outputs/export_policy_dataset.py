# -*- coding: utf-8 -*-
"""训练集导出（未跟踪）：把 v01.5 演示转成 SF/ROCKET 侧可直接消费的清单。

产物 outputs/policy_dataset_v015/：
  manifest.json      —— 每题的 zh/en 指令、多 seed 演示清单、帧数、列语义、
                        train/val 划分、每题 A/B/C 质量分级（demo_quality.json）
  tasks_en_v015.json —— 全 40 题的英文指令（规则翻译 + 自检）

不复制 hdf5（就地引用），出数侧按 manifest 组装。列语义：agent_pos 按
obs/agent_pos_names 分列，dropped_cols（静态碰撞体全零列）训练前滤掉。
"""
import glob
import json
import os
import re
import sys

import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# —— 规则翻译（zh→en），长键优先 ——
NOUN = [
    ("1.5 mL 微量离心管", "1.5 mL microcentrifuge tube"),
    ("50 mL 离心管", "50 mL centrifuge tube"),
    ("200 µL 枪头", "200 µL pipette tip"),
    ("100 mm 培养皿", "100 mm culture dish"),
    ("96 孔板", "96-well plate"),
    ("冻存管", "cryovial"),
    ("60 位离心管架", "60-position centrifuge tube rack"),
    ("25 位冻存盒", "25-position cryo box"),
    ("96 位枪头架", "96-position pipette tip rack"),
    ("A 号管架大管位", "the large-tube lanes of rack A"),
    ("B 号管架大管位", "the large-tube lanes of rack B"),
    ("A 号管架小管位", "the small-tube wells of rack A"),
    ("B 号管架小管位", "the small-tube wells of rack B"),
    ("CO2 培养箱下层搁板", "the lower shelf of the CO2 incubator"),
    ("CO2 培养箱上层搁板", "the upper shelf of the CO2 incubator"),
    ("生物安全柜台面", "the biosafety cabinet work surface"),
    ("计数仪样品托", "the cell counter sample tray"),
    ("液氮罐提筒位", "the liquid nitrogen tank canister positions"),
    ("实验台面", "the lab bench"),
    ("试剂槽", "the reagent reservoir"),
    ("100 mm 皿", "the 100 mm culture dish"),
    ("生物安全柜", "the biosafety cabinet"),
    ("A 号管架", "rack A"),
    ("B 号管架", "rack B"),
]
OPEN = {
    "生物安全柜前窗": "the biosafety cabinet front sash",
    "CO2 培养箱箱门": "the CO2 incubator door",
    "冻存盒滑盖": "the cryo box sliding lid",
    "液氮罐盖": "the liquid nitrogen tank lid",
    "计数仪仓盖": "the cell counter chamber lid",
    "C1000 机盖": "the C1000 thermal cycler lid",
    "5430 机盖": "the 5430 centrifuge lid",
}
CLOSE = {
    "生物安全柜前窗": "the biosafety cabinet front sash",
    "CO2 培养箱箱门": "the CO2 incubator door",
    "C1000 机盖": "the C1000 thermal cycler lid",
    "5430 机盖": "the 5430 centrifuge lid",
    "计数仪仓盖": "the cell counter chamber lid",
}
PRESS = {
    "C1000 压杆": "the C1000 lever",
    "CO2 培养箱气阀旋钮": "the CO2 incubator gas valve knob",
}


def noun(s):
    for zh, en in NOUN:
        s = s.replace(zh, en)
    return s


def one_sentence(s):
    s = s.strip().rstrip("。")
    m = re.fullmatch(r"打开(.+)", s)
    if m and m.group(1) in OPEN:
        return "Open %s." % OPEN[m.group(1)]
    m = re.fullmatch(r"压下(.+)", s)
    if m and m.group(1) in PRESS:
        return "Press down %s." % PRESS[m.group(1)]
    m = re.fullmatch(r"把(.+?)关上", s)
    if m and m.group(1) in CLOSE:
        return "Close %s." % CLOSE[m.group(1)]
    m = re.fullmatch(r"把(.+?)从(.+?)的第 (.+?) 位取出来，放进(.+?)的第 (.+?) 位", s)
    if m:
        obj, src, s1, tgt, s2 = m.groups()
        return ("Take %s from slot %s of %s and put it into slot %s of %s."
                % (noun(obj), s1, noun(src), s2, noun(tgt)))
    m = re.fullmatch(r"把(.+?)从(.+?)取出来，放到实验台面空着的地方", s)
    if m:
        return ("Take %s out of %s and place it in an empty spot on the lab bench."
                % (noun(m.group(1)), noun(m.group(2))))
    m = re.fullmatch(r"把(.+?)从(.+?)取出来，放进(.+?)的第 (.+?) 位", s)
    if m:
        obj, src, tgt, s2 = m.groups()
        return ("Take %s from %s and put it into slot %s of %s."
                % (noun(obj), noun(src), s2, noun(tgt)))
    m = re.fullmatch(r"把(.+?)从(.+?)取出来，放进(.+?)(?:内)?", s)
    if m:
        return ("Take %s out of %s and put it into %s."
                % (noun(m.group(1)), noun(m.group(2)), noun(m.group(3))))
    m = re.fullmatch(r"把(.+?)拿起来，放到实验台面空着的地方", s)
    if m:
        return ("Pick up %s and place it in an empty spot on the lab bench."
                % noun(m.group(1)))
    m = re.fullmatch(r"把(.+?)拿起来，放进(.+?)(?:内)?", s)
    if m:
        return ("Pick up %s and put it into %s." % (noun(m.group(1)), noun(m.group(2))))
    return None


def translate(zh):
    parts = [p for p in re.split(r"。\s*→\s*|。\s*", zh) if p.strip()]
    out = []
    for p in parts:
        e = one_sentence(p)
        if e is None:
            return None
        out.append(e)
    return " → ".join(out)


# —— 演示质量分层（来自 log_recarm_<tid>.txt 的 [arc_arm_conv] 收敛残差）——
# A：腕部真实到达物体且搬运段全程跟踪（approach≤0.02, legs≤0.06）
# B：到达没问题，搬运段个别腿丢跟踪（物体靠 kinematic 追写走完，演示可视真实）
# C：腕部根本够不着（approach≈0.9 m）→ 物体全靠钉位传送，演示不可用于模仿
QUALITY = {
    "spatial_02": ("A", "approach 0.014/0.009, legs ≤0.014"),
    "spatial_03": ("B", "approach 0.013/0.011, legs 0.55/1.30/1.52"),
    "spatial_04": ("A", "approach 0.012/0.011, legs ≤0.014"),
    "spatial_05": ("A", "approach 0.013/0.008, legs ≤0.015"),
    "spatial_07": ("A", "approach 0.014/0.012, legs ≤0.014"),
    "spatial_09": ("B", "approach 0.013/0.021, legs 0.18/1.45/1.31"),
    "object_02": ("B", "approach 0.014/0.008, legs ≤0.049（槽位接触余量小）"),
    "object_04": ("A", "approach 0.015/0.035, legs ≤0.015"),
    "object_05": ("B", "approach 0.014/0.012, legs 0.45/0.88/0.78"),
    "object_09": ("C", "approach 0.908/0.879 —— 腕部够不着，物体纯钉位传送"),
    "goal_00": ("B", "approach 0.013/0.012, legs 0.013/1.03/0.81"),
    "goal_01": ("C", "approach 0.012/0.010 但搬运段 PhysX 爆链（录制含 69 条 invalid transform）"),
    "goal_04": ("A", "approach 0.015/0.030, legs ≤0.017"),
    "goal_07": ("C", "approach 0.865/0.884 —— 腕部够不着，物体纯钉位传送"),
    "goal_08": ("A", "approach 0.014/0.010, legs ≤0.050"),
    "goal_09": ("B", "approach 0.014/0.025, legs 0.013/0.47/0.40"),
}


def main():
    td = json.load(open(os.path.join(REPO, "outputs", "task_suite",
                                     "tasks_v01.5_seed0.json"), encoding="utf-8"))
    en, bad = {}, []
    for t in td["tasks"]:
        e = translate(t["language"])
        if e is None or re.search(r"[\u4e00-\u9fff]", e):
            bad.append((t["id"], t["language"], e))
        else:
            en[t["id"]] = e
    if bad:
        print("!! 翻译未覆盖 %d 题：" % len(bad))
        for b in bad:
            print("   ", b)
        return 1

    dst_dir = os.path.join(REPO, "outputs", "policy_dataset_v015")
    os.makedirs(dst_dir, exist_ok=True)
    json.dump(en, open(os.path.join(dst_dir, "tasks_en_v015.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
    print("英文指令：40/40 全覆盖 → tasks_en_v015.json")

    demo_dir = os.path.join(REPO, "outputs", "demo_arm_v015")
    val = {"spatial_05", "object_04", "goal_08", "goal_04"}
    excluded_ids = {"object_09", "goal_07", "goal_01"}
    # 闭环复测注解（kin16 批之外的重复验证；完整数据在 policy_eval/ 产物里）
    repeats = {
        "goal_01": "2/3 success（批内 1 次 PhysX 爆链 NaN；复跑 2/2 毫米级）",
        "object_02": "0/3（槽内放手不稳定：2 次坠落 z=0.036，1 次弹飞 z=18.25）",
    }
    kin16 = {}
    kin16_p = os.path.join(REPO, "outputs", "policy_eval",
                           "policy_kin16_v01.5_seed0_isolated_sub_spatial.json")
    if os.path.exists(kin16_p):
        for r in json.load(open(kin16_p, encoding="utf-8"))["rows"]:
            kin16[r["id"]] = r

    def _rows(p):
        try:
            return {r["id"]: r for r in json.load(open(p, encoding="utf-8"))["rows"]}
        except Exception:
            return {}

    http_r = _rows(os.path.join(REPO, "outputs", "policy_eval",
                                "policy_http16c_v01.5_seed0_isolated_sub_spatial.json"))
    phys_r = _rows(os.path.join(REPO, "outputs", "policy_eval",
                                "policy_phys16_v01.5_seed0_isolated_sub_spatial.json"))
    # 逐条演示的自动质量分级（grade_demo_quality.py 产物，键=(题, seed)）
    quality_idx = {}
    dq_p = os.path.join(demo_dir, "demo_quality.json")
    if os.path.exists(dq_p):
        for r in json.load(open(dq_p, encoding="utf-8"))["rows"]:
            quality_idx[(r["id"], r["seed"])] = r

    def _demo_entry(tid, dp):
        stem = os.path.basename(dp)[len("reachable_"):-len(".hdf5")]
        seed = 0 if stem == tid else int(stem.rsplit("_seed", 1)[1])
        try:
            with h5py.File(dp, "r") as f:
                dd = f["data"]
                v = str(dd.attrs.get("success_verdict", "?"))
                nf = int(dd["actions_joint"].shape[0]) if "actions_joint" in dd \
                    else int(dd["actions"].shape[0])
                ks = json.loads(dd.attrs.get("image_keys", "[]"))
                ni = int(sum(dd[k].shape[0] for k in ks if k in dd))
        except Exception:
            v, nf, ni = "broken", None, None
        qi = quality_idx.get((tid, seed), {})
        return {"file": os.path.relpath(dp, REPO).replace("\\", "/"),
                "seed": seed, "frames": nf, "images": ni, "verdict": v,
                "tier": qi.get("tier"), "appr_max": qi.get("appr_max"),
                "legs_max": qi.get("legs_max"),
                "invalid_physx": qi.get("invalid_physx")}

    rows, skipped = [], []
    for t in td["tasks"]:
        tid = t["id"]
        if tid in excluded_ids:
            q, note = QUALITY.get(tid, ("?", ""))
            skipped.append({"id": tid, "quality": q, "reason": note})
            continue
        p = os.path.join(demo_dir, "reachable_%s.hdf5" % tid)
        if not os.path.exists(p):
            continue
        demo_files = [p] + sorted(glob.glob(os.path.join(
            demo_dir, "reachable_%s_seed*.hdf5" % tid)))
        demos = [_demo_entry(tid, dp) for dp in demo_files]
        usable = [x for x in demos
                  if x["verdict"] == "well-formed" and x["tier"] in ("A", "B")]
        with h5py.File(p, "r") as f:
            d = f["data"]
            names = json.loads(d.attrs.get("obs/agent_pos_names", "[]"))
            dropped = json.loads(d.attrs.get("dropped_cols", "[]"))
            keys = json.loads(d.attrs.get("image_keys", "[]"))
            nfr = int(d["actions_joint"].shape[0])
            nimg = int(sum(d[k].shape[0] for k in keys if k in d))
        keep = [n for n in names if n not in set(dropped)]
        q, qnote = QUALITY.get(tid, ("?", ""))
        rows.append({
            "id": tid,
            "family": tid.rsplit("_", 1)[0],
            "split": "val" if tid in val else "train",
            "quality": q,
            "quality_note": qnote,
            "closed_loop_kinematic": {
                "verdict": kin16.get(tid, {}).get("verdict"),
                "note": repeats.get(tid),
                "artifact": "outputs/policy_eval/policy_kin16_v01.5_seed0_isolated_sub_spatial.json",
            },
            "closed_loop_http": {
                "verdict": http_r.get(tid, {}).get("verdict"),
                "artifact": "outputs/policy_eval/policy_http16c_v01.5_seed0_isolated_sub_spatial.json",
            },
            "closed_loop_physical": {
                "verdict": phys_r.get(tid, {}).get("verdict"),
                "artifact": "outputs/policy_eval/policy_phys16_v01.5_seed0_isolated_sub_spatial.json",
            },
            "instruction_zh": t["language"],
            "instruction_en": en[tid],
            "demo": os.path.relpath(p, REPO).replace("\\", "/"),
            "n_demos": len(demos),
            "n_demos_usable": len(usable),
            "demos": demos,
            "frames": nfr,
            "images": nimg,
            "image_keys": keys,
            "agent_pos_cols": names,
            "agent_pos_keep": keep,
            "dropped_cols": dropped,
            "action_dim": 7,
            "track": "arc_arm_conv (腕部真实到达物体，kinematic 携带；闭环仅支持 kinematic 执行口径)",
        })
    train = [r for r in rows if r["split"] == "train"]
    valr = [r for r in rows if r["split"] == "val"]
    n_demo_total = sum(r["n_demos"] for r in rows)
    n_demo_usable = sum(r["n_demos_usable"] for r in rows)
    manifest = {
        "schema": "celllab-policy-dataset/v2",
        "suite": "v01.5", "seed": "0-19（多 seed 演示池，评测仍锚定 seed0）",
        "supported_tasks": "16/40（纯物体步，7 维关节动作可执行）；其中 %d 题演示物理真实可入训，"
                           "3 题剔除（object_09/goal_07 机械臂够不着、goal_01 搬运段 PhysX 爆链）。"
                           "每题种子 0–19 共 %d 条演示，A/B 且 well-formed 合计 %d 条"
                           % (len(rows), n_demo_total, n_demo_usable),
        "demo_quality_artifact": "outputs/demo_arm_v015/demo_quality.json（逐条 seed×题 分级 A/B/C）",
        "excluded_tasks": skipped,
        "demo_dir": os.path.relpath(demo_dir, REPO).replace("\\", "/"),
        "n_tasks": len(rows),
        "n_train": len(train), "n_val": len(valr),
        "train_ids": [r["id"] for r in train],
        "val_ids": [r["id"] for r in valr],
        "column_semantics": {
            "actions_joint": "7 维：6 关节位置目标(rad)+夹爪目标(rad, 0.82≈闭合)",
            "obs/agent_pos": "任务物体的世界坐标 xyz，按 agent_pos_names；dropped_cols 为静态体全零列，训练前滤掉",
            "obs/image": "global_tube 主视角 240x320 RGB",
            "obs/image_wrist1": "腕部视角",
            "obs/joint_positions": "12 维关节角",
            "obs/eef_pos": "wrist_3_link 世界坐标（跟随/可达性诊断）",
        },
        "language_policy": "训练用 instruction_en；zh 保留供双语/中文基线",
        "tasks": rows,
    }
    json.dump(manifest, open(os.path.join(dst_dir, "manifest.json"), "w",
                             encoding="utf-8"), ensure_ascii=False, indent=1)
    print("manifest：%d 题（train %d / val %d，演示 %d 条/可用 %d 条）→ %s"
          % (len(rows), len(train), len(valr), n_demo_total, n_demo_usable,
             os.path.relpath(os.path.join(dst_dir, "manifest.json"), REPO)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
