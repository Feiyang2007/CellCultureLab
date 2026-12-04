#!/bin/bash
# 笔记本侧 eval 对照链（台式机 ask #1）：
#   ① reachable HEAD 套件 ② unsolved HEAD 套件 ③ reachable 新套件 ④ unsolved 新套件
# 一次只开一个 Isaac；每次带重试（本机 Isaac 5.1 启动偶发驱动段错）。
cd "C:/Users/17690/Documents/FeiyangChen/30-Learing_by_Myself/Research/In_myResearch/VLA/Building_simulation_environment/CellCultureLab" || exit 1
PY="D:/IsaacSim5/env/Scripts/python.exe"
HEAD_TASKS="/d/Temp/celllab/tasks_v01.5_seed0_head.json"

run_one() {
  local tag="$1"; shift
  local log="outputs/log_eval_${tag}.txt"
  for i in 1 2 3; do
    echo "=== ${tag} 第 ${i} 次尝试 $(date +%H:%M:%S) ==="
    "$PY" -u scripts/eval_task_goal.py "$@" > "$log" 2>&1
    local rc=$?
    echo "rc=$rc"
    if grep -aq "判读汇总" "$log"; then echo "${tag} OK"; return 0; fi
    sleep 60
  done
  echo "${tag} FAILED"
  return 1
}

run_one "reachable_v01.5head" --mode reachable --suite v01.5head --tasks "$HEAD_TASKS" --seed 0 --gpu-cap --no-render
run_one "unsolved_v01.5head"  --mode unsolved  --suite v01.5head --tasks "$HEAD_TASKS" --seed 0 --gpu-cap --no-render
run_one "reachable_v01.5"     --mode reachable --suite v01.5 --seed 0 --gpu-cap --no-render
run_one "unsolved_v01.5"      --mode unsolved  --suite v01.5 --seed 0 --gpu-cap --no-render
echo "=== 全部完成 $(date +%H:%M:%S) ==="
grep -ah "判读汇总" outputs/log_eval_*.txt
