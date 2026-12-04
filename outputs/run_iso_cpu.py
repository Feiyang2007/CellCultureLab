# -*- coding: utf-8 -*-
"""逐题独立会话跑全量套件：每题一个 Isaac 进程，超时杀、结果合并。

为什么需要：12-02 深夜实录——release-z 0.004 时，spatial_00/01/02 之后
执行 spatial_03（Ø29.1 管插 Ø30 孔）会触发 PhysX 帧步不返回（py-spy：
主线程卡 SimulationApp.update，单线程满转），整会话被判死。单题同配置
干净通过 ⇒ 该风暴是"顺序上下文 × 入座姿态"的联合效应，逐题隔离是
在根因定案前唯一不靠运气拿全量证据的通道；且每题本就以出生态定义，
独立会话不改变可达性语义。

用法：
  D:/IsaacSim5/env/Scripts/python.exe scripts/run_suite_isolated.py \
      --mode reachable --suite v01.5 --seed 0 [--ids a,b] \
      [--release-z 0.004] [--timeout 420]
输出：outputs/task_suite/eval_<mode>_<suite>_seed<seed>_isolated.json
      （带 --ids 的子集跑写 ..._isolated_sub.json，不盖全量合并档）
退出码：0=全部有判定；2=有题超时（判 hang，不猜 well-formed）。
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="reachable", choices=["reachable", "unsolved"])
    ap.add_argument("--suite", default="v01.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--release-z", type=float, default=None)
    ap.add_argument("--timeout", type=float, default=420.0,
                    help="单题墙钟上限（秒）；卡帧会话靠它止损")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    suite_file = os.path.join(PROJ, "outputs", "task_suite",
                              "tasks_%s_seed%d.json" % (a.suite, a.seed))
    data = json.load(open(suite_file, encoding="utf-8"))
    tasks = data["tasks"] if isinstance(data, dict) and "tasks" in data else data
    ids = ([t["id"] for t in tasks] if not a.ids
           else [s for s in a.ids.split(",") if s])

    rows, n_hang = [], 0
    for i, tid in enumerate(ids, 1):
        cmd = [a.python, "-u", os.path.join(PROJ, "outputs", "eval_cpu_wrap.py"),
               "--mode", a.mode, "--suite", a.suite, "--seed", str(a.seed),
               "--ids", tid, "--gpu-cap", "--no-render"]
        if a.release_z is not None:
            cmd += ["--release-z", str(a.release_z)]
        log = os.path.join(PROJ, "outputs", "log_iso_%s_%s.txt" % (a.mode, tid))
        t0 = __import__("time").time()
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            try:
                subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=a.timeout, cwd=PROJ)
            except subprocess.TimeoutExpired:
                pass
        dt = __import__("time").time() - t0
        row = None
        try:
            res = json.load(open(os.path.join(
                PROJ, "outputs", "task_suite",
                "eval_%s_%s_seed%d_%s.json" % (a.mode, a.suite, a.seed, tid)),
                encoding="utf-8"))
            rs = res.get("rows") or []
            row = rs[0] if rs else None
        except Exception:
            row = None
        if row is None:
            row = {"id": tid, "verdict": "hang", "detail": None}
            n_hang += 1
        rows.append(row)
        print("[%2d/%2d] %-14s %-12s %5.1fs" % (i, len(ids), tid,
                                                row.get("verdict"), dt), flush=True)

    out = {"mode": a.mode, "suite": a.suite, "seed": a.seed,
           "isolated": True, "rows": rows,
           "tally": _tally(rows)}
    # 子集复跑不能盖掉全量合并档（12-03 台式机踩过：--ids 复验把 tracked
    # 的 40/40 合并 JSON 临时覆盖，得手动 git restore）。带 --ids 加 _sub。
    tag = "_sub" if a.ids else ""
    dst = os.path.join(PROJ, "outputs", "task_suite",
                       "eval_%s_%s_seed%d_isolated%s.json"
                       % (a.mode, a.suite, a.seed, tag))
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→", dst)
    return 0 if n_hang == 0 else 2


def _tally(rows):
    t = {}
    for r in rows:
        t[r.get("verdict")] = t.get(r.get("verdict"), 0) + 1
    return t


if __name__ == "__main__":
    raise SystemExit(main())
