#!/usr/bin/env bash
# 把过闸的高清片子与图刷到桌面交付包。docx 里的视频是相对链接
# videos/demo_<id>_<中文名>.mp4，所以按这个名字覆盖，不改链接。
# 只写包内，不再往桌面根目录散文件。
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
PKG="/c/Users/17690/Desktop/细胞培养实验室_汇报_20261201"

declare -A V=(
  [object_02]=demo_object_02_96孔板取放.mp4
  [spatial_02]=demo_spatial_02_50mL管换架.mp4
  [long_horizon_00]=demo_long_horizon_00_开盖取管.mp4
)
for id in "${!V[@]}"; do
  f="$SRC/videos_hd/reachable_$id.mp4"
  [[ -f "$f" ]] || { echo "!! 缺 $f"; continue; }
  # 本目录 videos/ 也刷：docx 里的相对链接就是指向这里
  cp -f "$f" "$SRC/videos/${V[$id]}"
  cp -f "$f" "$PKG/videos/${V[$id]}"
  echo "  片子 $id → ${V[$id]}（$(stat -c%s "$f") B）"
done

cp -f "$SRC"/figs/shot_*.png "$PKG/figs/"
cp -f "$SRC/汇报.md"   "$PKG/汇报.md"
cp -f "$SRC/汇报.docx" "$PKG/汇报.docx"
[[ -f "$SRC/汇报.html" ]] && cp -f "$SRC/汇报.html" "$PKG/汇报.html"
cp -f "$SRC/发言稿_400字.txt" "$PKG/发言稿_400字.txt"
echo "桌面已刷新：$PKG"
