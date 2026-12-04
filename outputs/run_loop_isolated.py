# -*- coding: utf-8 -*-
"""逐题独立进程跑闭环策略评测（未跟踪）：与判读口径一致的隔离协议。

每题一个 Isaac 进程（不入 restore、不跨题污染），合并档写
outputs/policy_eval/policy_<tag>_<suite>_seed<n>_isolated[_sub_<组>].json。

用法：
  python outputs/run_loop_isolated.py --suite v01.5 --seed 0 \
      --ids spatial_04,goal_00 [--grasp physical] [--policy replay|http] \
      [--demo outputs/demo_arm_v015] [--url http://127.0.0.1:8765] \
      [--max-frames 600] [--timeout 600] [--tag loop16]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
ENTRY = os.path.join(HERE, "eval_policy_loop.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="v01.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--policy", default="replay", choices=["replay", "http"])
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--grasp", default="kinematic", choices=["kinematic", "physical"])
    ap.add_argument("--grasp-r", type=float, default=0.15)
    ap.add_argument("--demo", default=os.path.join(PROJ, "outputs", "demo_arm_v015"))
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--settle", type=int, default=45)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--log-prefix", default="log_loop")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    ids = [s.strip() for s in a.ids.split(",") if s.strip()]
    tag = a.tag or ("%s_%s" % (a.policy, a.grasp))
    rows = []
    env = dict(os.environ, LOOP_NO_RESTORE="1")  # 逐题隔离 = 每题新场景，restore 无用且有害
    for i, tid in enumerate(ids, 1):
        sub_name = "policy_%s_sub_%s_%s_seed%d.json" % (tag, tid, a.suite, a.seed)
        dst = os.path.join(PROJ, "outputs", "policy_eval", sub_name)
        if os.path.exists(dst):
            os.remove(dst)
        cmd = [a.python, "-u", ENTRY,
               "--suite", a.suite, "--seed", str(a.seed),
               "--ids", tid, "--gpu-cap", "--robot", "1",
               "--loop-policy", a.policy,
               "--loop-grasp", a.grasp,
               "--loop-grasp-r", str(a.grasp_r),
               "--loop-demo", a.demo,
               "--loop-max-frames", str(a.max_frames),
               "--loop-settle", str(a.settle),
               "--loop-tag", "%s_sub_%s" % (tag, tid)]
        if a.policy == "http":
            cmd += ["--loop-url", a.url]
        log = os.path.join(PROJ, "outputs", "%s_%s.txt" % (a.log_prefix, tid))
        t0 = time.time()
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            try:
                subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=a.timeout, cwd=PROJ, env=env)
            except subprocess.TimeoutExpired:
                pass
        dt = time.time() - t0
        row = {"id": tid, "verdict": "no-result", "detail": None,
               "frames": None, "secs": round(dt, 1)}
        try:
            with open(dst, encoding="utf-8") as f:
                r0 = json.load(f)["rows"][0]
            row.update({"verdict": r0.get("verdict"), "detail": r0.get("detail"),
                        "frames": r0.get("frames"),
                        "grasp": r0.get("grasp"),
                        "queries": r0.get("queries")})
        except Exception:
            pass
        rows.append(row)
        print("[%2d/%2d] %-14s %-12s %-8s %5s帧 %6.1fs"
              % (i, len(ids), tid, row["verdict"], row.get("grasp") or "",
                 row["frames"], dt), flush=True)

    tally = {}
    for r in rows:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    out = {"mode": "policy-loop", "policy": a.policy,
           "url": a.url if a.policy == "http" else None,
           "grasp": a.grasp, "suite": a.suite, "seed": a.seed,
           "demo": os.path.relpath(a.demo, PROJ).replace("\\", "/"),
           "isolated": True, "rows": rows, "tally": tally}
    sub = "" if not a.ids else "_sub_" + ids[0].rsplit("_", 1)[0]
    dst = os.path.join(PROJ, "outputs", "policy_eval",
                       "policy_%s_%s_seed%d_isolated%s.json"
                       % (tag, a.suite, a.seed, sub if len(ids) < 40 else ""))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("合计：", json.dumps(tally, ensure_ascii=False))
    print("→", dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
