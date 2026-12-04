# -*- coding: utf-8 -*-
"""逐题独立会话跑全量取数（记录模式）：每题一个 Isaac 进程 + 超时杀 + 汇总。
入口固定 outputs/rec_outage_patch.py（未跟踪补丁：视图空窗跳帧、
stop 时按最后已知位姿回写 USD），不动已提交脚本。

用法：
  python outputs/run_record_isolated.py --suite v01.5 --seed 0 \
      [--ids a,b] [--out outputs/demo_data_v015] [--timeout 700]

产物：
  <out>/reachable_<tid>[_seedN].hdf5
  outputs/log_rec_<tid>.txt
  outputs/task_suite/eval_reachable_v01.5_seed0_<tid>.json（每题判读详情）
  outputs/task_suite/record_<suite>_seed<seed>_isolated[_sub].json（合并档）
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="v01.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default=os.path.join(PROJ, "outputs", "demo_data_v015"))
    ap.add_argument("--timeout", type=float, default=700.0,
                    help="单题墙钟上限（秒）")
    ap.add_argument("--transport", type=int, default=30)
    ap.add_argument("--rec-stride", type=int, default=5)
    ap.add_argument("--cams", default="global_tube,robot1_wrist")
    ap.add_argument("--robot", default="1")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--extra", default="",
                    help="附加传给录制入口的参数串（shlex 切分），如 '--robot-grasp'")
    ap.add_argument("--json-tag", default="",
                    help="合并档命名后缀（默认 _sub_<组>；防止覆盖既有正式档）")
    ap.add_argument("--log-prefix", default="log_rec",
                    help="每题日志前缀（默认 log_rec，避免覆盖既有批次日志）")
    a = ap.parse_args()

    suite_file = os.path.join(PROJ, "outputs", "task_suite",
                              "tasks_%s_seed%d.json" % (a.suite, a.seed))
    data = json.load(open(suite_file, encoding="utf-8"))
    tasks = data["tasks"] if isinstance(data, dict) and "tasks" in data else data
    task_by_id = {t["id"]: t for t in tasks if isinstance(t, dict) and "id" in t}
    ids = ([t["id"] for t in tasks] if not a.ids
           else [s for s in a.ids.split(",") if s])
    os.makedirs(a.out, exist_ok=True)

    seed_tag = "" if a.seed == 0 else "_seed%d" % a.seed
    rows = []
    for i, tid in enumerate(ids, 1):
        cmd = [a.python, "-u", ENTRY,
               "--mode", "reachable", "--suite", a.suite,
               "--seed", str(a.seed), "--ids", tid, "--gpu-cap",
               "--record", a.out,
               "--transport", str(a.transport),
               "--rec-stride", str(a.rec_stride),
               "--cams", a.cams, "--robot", a.robot]
        scene = (task_by_id.get(tid) or {}).get("scene")
        if scene:
            # 逐题独立场景（资产展示套件用）。必须传绝对路径：Isaac 的
            # open_stage 对相对路径会开成空舞台（实测无 physicsScene/机器人）。
            cmd += ["--scene", scene if os.path.isabs(scene)
                    else os.path.join(PROJ, scene)]
        if a.extra:
            import shlex
            cmd += shlex.split(a.extra)
        log = os.path.join(PROJ, "outputs", "%s_%s.txt" % (a.log_prefix, tid))
        t0 = time.time()
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            try:
                subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=a.timeout, cwd=PROJ)
            except subprocess.TimeoutExpired:
                pass
        dt = time.time() - t0
        h5 = os.path.join(a.out, "reachable_%s%s.hdf5" % (tid, seed_tag))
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
        print("[%2d/%2d] %-16s %-14s %s帧 %s图 %6.1fs"
              % (i, len(ids), tid, verdict, nf, nimg, dt), flush=True)

    out = {"mode": "record", "suite": a.suite, "seed": a.seed,
           "isolated": True,
           "dir": os.path.relpath(a.out, PROJ).replace("\\", "/"),
           "rows": rows, "tally": _tally(rows)}
    tag = a.json_tag or ("" if not a.ids else "_sub_" + ids[0].rsplit("_", 1)[0])
    dst = os.path.join(PROJ, "outputs", "task_suite",
                       "record_%s_seed%d_isolated%s.json" % (a.suite, a.seed, tag))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("合计：", json.dumps(out["tally"], ensure_ascii=False))
    print("→", dst)
    return 0


def _tally(rows):
    t = {}
    for r in rows:
        t[r["verdict"]] = t.get(r["verdict"], 0) + 1
    return t


if __name__ == "__main__":
    raise SystemExit(main())
