#!/usr/bin/env bash
# 任务套件复现引导：把「克隆 → 盘点 → 生成任务」串成一条命令，缺件时明确报缺什么。
#
#   bash scripts/bootstrap_suite.sh                 # 全跑（只到生成任务 JSON）
#   bash scripts/bootstrap_suite.sh --regen-props   # A 类工位资产丢了就先按脚本重建再盘点
#   bash scripts/bootstrap_suite.sh --skip-survey    # 清单已在盘上，只重跑 task_defs
#
# 红线：本脚本**只碰 CPU 的部分**（survey_scene_assets.py / task_defs.py 走 _pxr_env，
# 不启 SimulationApp，不动 GPU）。判据那步（eval_task_goal.py）要开 Isaac，
# 只在最后把命令打出来给人看，绝不代跑 —— 取数期间多开一个 Isaac 会双崩。
#
# 背景见 docs/仓库复现性_20261201.md。

set -uo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")/.." && pwd)"
cd "$ROOT" || exit 1

PY="${CELLLAB_PY:-D:/IsaacSim5/env/Scripts/python.exe}"
SUITE="tasks/celllab_suite_v01.yaml"
SEED=0
SKIP_SURVEY=0
REGEN_PROPS=0

while [ $# -gt 0 ]; do
  case "$1" in
    --python) PY="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --skip-survey) SKIP_SURVEY=1; shift ;;
    --regen-props) REGEN_PROPS=1; shift ;;
    -h|--help) sed -n '1,20p' "$0"; exit 0 ;;
    *) echo "未知参数：$1"; exit 2 ;;
  esac
done

MISSING=0
say() { printf '%s\n' "$*"; }
bad() { printf '!! 缺件：%s\n' "$*"; MISSING=1; }
ok() { printf '   ok  %s\n' "$*"; }

# ---------------------------------------------------------------- 0. 解释器
say "== 0/5 解释器 =="
if [ ! -f "$PY" ]; then
  bad "找不到 Python：$PY（设 CELLLAB_PY 或传 --python，必须是指向装了 isaacsim 的那个 venv）"
  exit 1
fi
# 只做 pxr 引导，不开 app；引导失败 = 这台机器跑不了离线盘点
if "$PY" -c "import sys; sys.path.insert(0,'scripts'); import _pxr_env; _pxr_env.bootstrap(); print('   ok  pxr 可用（CPU，未启 SimulationApp）')" 2>/dev/null; then
  :
else
  bad "pxr 引导失败：需要 ISAAC_ROOT 指向带 extscache 的 Isaac 安装，或用装了 isaacsim 包的 venv"
  exit 1
fi

# ------------------------------------------------- 1. 规格 YAML（真源，没备选）
say "== 1/5 任务规格 YAML =="
if [ ! -f "$SUITE" ]; then
  bad "$SUITE 不在版本控制里，本机也没这份。它是整套 40 题的母本，丢了就只能凭 docs 反推。
        从工作副本补：copy \"<你的工作副本>\\tasks\\celllab_suite_v01.yaml\" tasks\\
        然后 git add tasks/ 提交（详见 docs/仓库复现性_20261201.md）"
  exit 1
fi
ok "$SUITE ($(wc -c <"$SUITE" | tr -d ' ') 字节)"

# YAML 里写着要哪个场景、哪份清单、产物叫什么版本 —— 别在脚本里抄第二份，会飘
read -r VER SCENE INV <<<"$("$PY" - "$SUITE" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(d["version"], d["base_scene"], d["inventory"])
PY
)"
say "   套件版本=$VER  场景=$SCENE  清单=$INV"

# -------------------------------------------------- 2. 场景与它的资产闭包
say "== 2/5 场景资产闭包 =="
if [ ! -f "$SCENE" ]; then
  bad "基础场景 $SCENE 不在盘上"
else
  ok "$SCENE"
  # 递归解 @...@ 引用，只看 .usd/.usda/.usdc/.usdz；这条闭包缺一个文件，
  # 盘点就会静悄悄少一堆锚点（v09 的 WorkSlots 就是这么没的），所以先盘再查。
  closure_missing() {
    "$PY" - "$SCENE" <<'PY'
import os, re, sys
scene = os.path.abspath(sys.argv[1]).replace("\\", "/")
REF = re.compile(r"@[A-Za-z0-9_./ +-]*?\.usd[ac]?@|@[A-Za-z0-9_./ +-]*?\.usdz@")
seen, missing = set(), set()
def scan(p, d=0):
    if p in seen or d > 16:
        return
    seen.add(p)
    if not os.path.isfile(p):
        missing.add(p)
        return
    if os.path.getsize(p) > 60 * 1024 * 1024:
        return
    base = os.path.dirname(p)
    for m in REF.findall(open(p, "rb").read().decode("latin-1")):
        scan(os.path.normpath(base + "/" + m[1:-1]).replace("\\", "/"), d + 1)
scan(scene)
for p in sorted(missing):
    print(os.path.relpath(p, os.path.dirname(os.path.dirname(scene))).replace("\\", "/"))
PY
  }
  LOST="$(closure_missing)"
  if [ -n "$LOST" ]; then
    printf '   盘上缺 %d 个被引用的资产：\n' "$(printf '%s\n' "$LOST" | grep -c .)"
    printf '!! 缺件：%s\n' $LOST
    if [ "$REGEN_PROPS" = "1" ]; then
      say "== 2b. 重建 A 类工位资产（纯 pxr 写 USD，不开 app）=="
      # 这条脚本没引用到 v07 清单时会「无法与既有场景比邻」并以非 0 退出，
      # 但资产照样写出 —— 所以这里只看资产有没有落地，不看返回码。
      "$PY" scripts/build_stations_a_class.py --write
      LOST2="$(closure_missing)"
      if [ -z "$LOST2" ]; then
        say "   ok  重建后闭包完整（槽位锚点的载体回来了）"
      else
        bad "重建后仍缺：$(echo $LOST2)
        说明 scripts/build_stations_a_class.py 与场景之间也飘了，得从工作副本手取 assets/props/celllab/"
      fi
    else
      bad "这些是 A 类五台工位（生物安全柜/CO2 培养箱/计数仪/冻存盒/液氮罐）的载体，
        SlotAnchors 就写在里面；不补上盘点会静悄悄少 50 个槽位锚点，
        task_defs 只在最后甩一句「容器 biosafety_work 的正则匹配到 0 个槽位」。
        两条路：(a) 把 assets/props/celllab/*.usda 提交进仓库（共 36 KB，见复现性文档）；
                (b) 加 --regen-props，用已提交的 scripts/build_stations_a_class.py --write 现推。"
      # 这里不能硬着头皮往下盘点：那会往 outputs/task_suite/ 写一份少 50 个锚点的残清单，
      # 一旦被人当成基线提交，症状就从「报错」变成「悄悄算错」。
      say "结论：缺件未补齐，停在盘点之前。补法见 docs/仓库复现性_20261201.md"
      exit 1
    fi
  else
    ok "资产闭包完整"
  fi
fi

# ------------------------------------------------------------ 3. 盘点
say "== 3/5 场景盘点 =="
mkdir -p "$(dirname "$INV")" || exit 1
if [ "$SKIP_SURVEY" = "1" ] && [ -f "$INV" ]; then
  ok "沿用已有清单 $INV"
else
  if "$PY" scripts/survey_scene_assets.py "$SCENE" --out "$INV"; then
    ok "→ $INV"
  else
    bad "survey_scene_assets.py 跑失败（上面是原始报错）"
    exit 1
  fi
fi

# ----------------------------------------- 4. 锚点预检 + 生成任务（CPU）
say "== 4/5 锚点预检与任务生成 =="
# YAML 里每条 pattern 都得在清单里命中，否则 task_defs 只在最后报一句
# "匹配到 0 个槽位"，看不出到底是哪台设备的资产没提交。这里提前逐条对。
"$PY" - "$SUITE" "$INV" <<'PY'
import json, re, sys
import yaml
suite, inv_path = sys.argv[1], sys.argv[2]
d = yaml.safe_load(open(suite, encoding="utf-8"))
inv = json.load(open(inv_path, encoding="utf-8"))
rigid = [r["path"] for r in inv.get("rigid_bodies", [])]
groups = inv.get("slot_anchors", [])
gpaths = [a["path"] for a in groups]
zero = []
for name, o in (d.get("objects") or {}).items():
    pat = o.get("prim_pattern")
    if pat and not any(re.match(pat, p) for p in rigid):
        zero.append(("objects", name, pat))
    hs = o.get("home_slots")
    if hs and not any(re.match(hs, p) for p in gpaths):
        zero.append(("objects.home_slots", name, hs))
for kind in ("receptacles", "containers"):
    for name, c in (d.get(kind) or {}).items():
        pat = c.get("pattern")
        if c.get("kind") == "slot_group" and pat and not any(re.match(pat, p) for p in gpaths):
            zero.append((kind, name, pat))
print("   清单：刚体 %d，槽位锚点 %d，槽位组 %d，关节工位 %d"
      % (len(rigid), len(groups), len({a['group'] for a in groups}), len(inv.get("joint_stations", []))))
if zero:
    for sec, name, pat in zero:
        print("!! 缺锚点：[%s] %s  正则 %s 命中 0 条" % (sec, name, pat))
    print("   → 八成是这些槽位所在的资产没进版本控制（对照第 2 步的缺件清单）。")
else:
    print("   ok  YAML 里所有 prim_pattern / pattern 都能在清单里查到")
sys.exit(1 if zero else 0)
PY
[ $? -ne 0 ] && MISSING=1

OUT="outputs/task_suite/tasks_${VER}_seed${SEED}.json"
if [ "$MISSING" = "1" ]; then
  say "!! 带缺件继续跑 task_defs 只会得到同一句「匹配到 0 个槽位」，这里停住。"
else
  if "$PY" scripts/task_defs.py --suite "$SUITE" --seed "$SEED" --out "$OUT"; then
    ok "→ $OUT ($(wc -c <"$OUT" | tr -d ' ') 字节)"
  else
    bad "task_defs.py 跑失败"
    exit 1
  fi
fi

# ---------------------------------------------------------- 5. 判据（不执行）
say "== 5/5 判据命令（GPU，本脚本不代跑）=="
cat <<EOF
   要跑 40 题基线，在**没有别的 Isaac 进程**时手动执行：
       "$PY" -u scripts/eval_task_goal.py --mode reachable --no-render --suite $VER --seed $SEED
   产物：outputs/task_suite/eval_reachable_${VER}_seed${SEED}.json
   注意三件事：
     1) --suite 传的是版本号，不是 YAML 路径（task_defs 的 --suite 才是路径），
        它去找 outputs/task_suite/tasks_<版本>_seed<种子>.json，就是上一步的产物；
     2) 一次只开一个 Isaac 实例，先 tasklist | grep -i python 看清；
     3) 仓库里现存的 eval_reachable_v01.4_seed0.json 只有 1 题，是冒烟件，
        真正的 40 题基线在 v01.3（tasks_v01.4 与 tasks_v01.3 字节相同，只是当时改名重跑过）。
EOF

[ "$MISSING" = "1" ] && { say "结论：缺件未补齐，只做到预检为止。补法见 docs/仓库复现性_20261201.md"; exit 1; }
say "结论：盘点→任务 JSON 已通，判据命令见上。"
