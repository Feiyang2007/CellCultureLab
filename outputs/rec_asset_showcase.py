# -*- coding: utf-8 -*-
"""资产展示特写重录（未跟踪）：跟拍特写机位 + 640 宽渲染。

与 run_record_isolated.py 同一配方（REC_ARM_CONV / rec_outage_patch 入口 /
逐题隔离），只加相机取景参数：
  --cam-follow auto --cam-closeup <half> --rec-size 480x640
远端机位 global_tube 不动，首帧按 PhysX 实际位姿对光轴，之后逐帧跟物体
平移（z 过半），焦距按半幅反算 → 物体全程大占画面。

用法：python outputs/rec_asset_showcase.py [--ids a,b] [--out outputs/demo_assets_closeup]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
ENTRY = os.path.join(HERE, "rec_outage_patch.py")

# 半幅（米）：画面宽 = 2*half。约束：抬升段物体相对画面中心上移
# ~(hover+lift)/2≈0.08 m，需 < 0.75*half；同时尽量放大物体。
HALF = {
    "asset_tube1p5": 0.17,
    "asset_tube50": 0.18,
    "asset_tip200": 0.16,
    "asset_cryovial": 0.16,
    "asset_dish100": 0.18,
    "asset_wellplate96": 0.22,
    "asset_reservoir": 0.17,
}

# 真抓取（REC_ARM_GRASP=1）用官方 2F-85 换装场景（_go：gripper_official_v01
# 停用旧 Gripper*Temp、无 PadBox/CAD 指片烘焙）。宽件（皿 Ø89 / 板 80×120 >
# 钳口 84.1mm 安全侧隙）教师在场景上走"推挡"演示；枪头用躺倒位姿。
GRASP_SCENE = {
    "asset_tube1p5": "outputs/scenes/asset_tube_1p5ml_go.usda",
    "asset_tube50": "outputs/scenes/asset_tube_50ml_go.usda",
    "asset_tip200": "outputs/scenes/asset_tip_200ul_go.usda",
    "asset_cryovial": "outputs/scenes/asset_cryovial_go.usda",
    "asset_dish100": "outputs/scenes/asset_dish_100mm_go.usda",
    "asset_reservoir": "outputs/scenes/asset_reservoir_go.usda",
    "asset_wellplate96": "outputs/scenes/asset_wellplate_96_go.usda",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default=os.path.join(PROJ, "outputs",
                                                 "demo_assets_closeup_hd"))
    ap.add_argument("--timeout", type=float, default=700.0)
    ap.add_argument("--transport", type=int, default=30)
    ap.add_argument("--rec-stride", type=int, default=5)
    ap.add_argument("--rec-size", default="720x960",
                    help="高x宽（Isaac Camera 传 (宽,高)）")
    a = ap.parse_args()

    suite_file = os.path.join(PROJ, "outputs", "task_suite",
                              "tasks_v01.5_assets_seed0.json")
    tasks = json.load(open(suite_file, encoding="utf-8"))["tasks"]
    task_by_id = {t["id"]: t for t in tasks}
    ids = ([t["id"] for t in tasks] if not a.ids
           else [s for s in a.ids.split(",") if s])
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for i, tid in enumerate(ids, 1):
        scene = task_by_id[tid]["scene"]
        grasp = bool(os.environ.get("REC_ARM_GRASP")) and tid in GRASP_SCENE
        if grasp:
            scene = GRASP_SCENE[tid]
        cmd = [sys.executable, "-u", ENTRY,
               "--mode", "reachable", "--suite", "v01.5_assets",
               "--seed", "0", "--ids", tid, "--gpu-cap",
               "--record", a.out,
               "--transport", str(a.transport),
               "--rec-stride", str(a.rec_stride),
               "--cams", "global_tube,robot1_wrist", "--robot", "1",
               "--cam-follow", "auto",
               "--cam-closeup", str(HALF[tid]),
               "--rec-size", a.rec_size,
               "--scene", scene if os.path.isabs(scene)
               else os.path.join(PROJ, scene)]
        if grasp:
            cmd.append("--robot-grasp")
        log = os.path.join(PROJ, "outputs", "log_closeup_%s.txt" % tid)
        # 判读只认本次产物：先删旧 hdf5，否则崩溃/超时的 run 会拿上次
        # 的文件判成 well-formed（2026-12-03 reservoir 20s 崩溃仍报 742 帧）
        h5 = os.path.join(a.out, "reachable_%s.hdf5" % tid)
        if os.path.exists(h5):
            os.remove(h5)
        t0 = time.time()
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            try:
                subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=a.timeout, cwd=PROJ)
            except subprocess.TimeoutExpired:
                pass
        dt = time.time() - t0
        verdict, nf, nimg = "no-sample", None, None
        try:
            with h5py.File(h5) as f:
                d = f["data"]
                verdict = str(d.attrs.get("success_verdict", "?"))
                nf = int(d["actions"].shape[0])
                keys = json.loads(d.attrs.get("image_keys", "[]"))
                nimg = int(sum(d[k].shape[0] for k in keys if k in d))
        except Exception:
            pass
        rows.append({"id": tid, "verdict": verdict, "frames": nf,
                     "images": nimg, "secs": round(dt, 1)})
        print("[%2d/%2d] %-18s %-14s %s帧 %s图 %6.1fs"
              % (i, len(ids), tid, verdict, nf, nimg, dt), flush=True)

    tally = {}
    for r in rows:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    out = {"mode": "record", "suite": "v01.5_assets", "seed": 0,
           "isolated": True, "closeup": HALF,
           "dir": os.path.relpath(a.out, PROJ).replace("\\", "/"),
           "rows": rows, "tally": tally}
    dst = os.path.join(PROJ, "outputs", "task_suite",
                       "record_v01.5_assets_seed0_isolated_closeup.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    print("合计：", json.dumps(tally, ensure_ascii=False))
    print("→", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
