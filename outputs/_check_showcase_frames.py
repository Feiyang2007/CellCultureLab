# -*- coding: utf-8 -*-
"""抽帧目检：每视频取 3 个时刻拼一条 JPEG。"""
import os

import imageio.v2 as iio
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "asset_showcase")
CHK = os.path.join(OUT, "_check")
IDS = ["asset_tube1p5", "asset_tube50", "asset_tip200", "asset_cryovial",
       "asset_dish100", "asset_wellplate96", "asset_reservoir"]
FRACS = [0.45, 0.65, 0.85]


def main():
    os.makedirs(CHK, exist_ok=True)
    for tid in IDS:
        rd = iio.get_reader(os.path.join(OUT, tid + ".mp4"))
        n = rd.count_frames()
        picks = [int(f * n) for f in FRACS]
        frames = {}
        for i, fr in enumerate(rd):
            if i in picks:
                frames[i] = fr
            if len(frames) == len(picks):
                break
        rd.close()
        strips = [Image.fromarray(frames[p]) for p in picks]
        w = max(s.width for s in strips)
        h = sum(s.height for s in strips)
        canvas = Image.new("RGB", (w, h))
        y = 0
        for s in strips:
            canvas.paste(s, (0, y))
            y += s.height
        canvas.thumbnail((900, 1400))
        fp = os.path.join(CHK, tid + "_strip.jpg")
        canvas.save(fp, quality=82)
        print(tid, "n=%d picks=%s ->" % (n, picks), fp, flush=True)


if __name__ == "__main__":
    main()
