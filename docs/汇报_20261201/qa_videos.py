"""演示片子验收：分辨率、帧数、首末净变化与变化分布，以及原生分辨率静帧拼图。

上一版交付被否掉的原因是两个：源只有 640x480 还裁小窗 Lanczos 放大（糊），
以及录制没开 --transport（帧间几乎不变＝看着静止）。所以这里把这两件事
变成数字：宽度不够或净变化/变化占比不达标就别往报告里放。

用法：python qa_videos.py <视频目录> <输出前缀>
"""
import glob
import os
import sys

import cv2
import numpy as np

# 一帧里相对上一帧的平均灰度差（0-255）。低于这条线就当作"看着没动"。
MIN_MEAN_DIFF = 2.0
MIN_P90_DIFF = 3.0
# 交付分辨率下限（宽），低于它就是 upscale 出来的假高清。
MIN_WIDTH = 960
# 判「看着在动」的两条。不用「整幅逐帧平均灰度差」：白管架放在白台面上时它会骗人——
# 96 孔板实测在画面里走了 226 px，逐帧平均却只有 0.31，因为增量被摊到 110 对帧上、
# 又和背景同色。改成看整片子的结果：
#   net  = 首帧与末帧的整幅平均灰度差（片子讲完了一件事，前后画面必须不一样）
#   spread = 有可见变化的帧对占比（防止"跳一下然后一动不动"蒙混过关）
MIN_NET_DIFF = 3.0
MIN_SPREAD = 0.25


def probe(path):
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = []
    small = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        small.append(cv2.resize(g, (320, int(320 * h / max(1, w)))).astype("float32"))
    cap.release()
    if len(small) < 2:
        return None
    dif = np.array([np.abs(b - a).mean() for a, b in zip(small, small[1:])])
    # 变化最大那对帧里，差异超过阈值的像素占比＝画面里真在动的面积
    k = int(np.argmax(dif))
    box = np.abs(small[k + 1] - small[k]) > 12
    subj = float(box.mean())
    # 首帧跳变 vs 后续中位差：机位在录制中途被改过（比如特写写 USD 的时机晚于第一帧取样）
    # 会表现成"第 0→1 帧整幅大变、之后一动不动"，和"物体真没动"是两回事，得分开报。
    jump = float(np.abs(small[1] - small[0]).mean())
    tail = float(np.median(dif[1:])) if len(dif) > 1 else 0.0
    net = float(np.abs(small[-1] - small[0]).mean())
    spread = float((dif >= 0.5).mean())
    return {
        "path": path, "w": w, "h": h, "fps": fps, "n": len(frames),
        "dur": len(frames) / fps if fps else 0.0,
        "mean": float(dif.mean()), "p90": float(np.percentile(dif, 90)),
        "max": float(dif.max()), "peak_pair": (k, k + 1), "subj": subj,
        "jump": jump, "tail": tail, "net": net, "spread": spread,
        "frames": frames,
    }


def contact_sheet(info, out, tiles=4):
    """等间隔抽 tiles 帧拼一行，缩放到宽 1600（只缩不放）。"""
    fr = info["frames"]
    idx = [int(round(i * (len(fr) - 1) / (tiles - 1))) for i in range(tiles)]
    tiles_img = []
    for i in idx:
        im = fr[i].copy()
        cv2.rectangle(im, (8, 8), (190, 46), (0, 0, 0), -1)
        cv2.putText(im, "frame %d" % i, (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles_img.append(im)
    tw = tiles_img[0].shape[1]
    gh = min(t.shape[0] for t in tiles_img)
    row = np.hstack([t[:gh] for t in tiles_img])
    scale = min(1.0, 1600.0 / row.shape[1])
    if scale < 1.0:
        row = cv2.resize(row, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out, row)
    return out, row.shape[1], row.shape[0]


def main(vdir, prefix):
    paths = sorted(glob.glob(os.path.join(vdir, "*.mp4")))
    if not paths:
        print("!! %s 下没有 mp4" % vdir)
        return 1
    rows = []
    for p in paths:
        info = probe(p)
        if info is None:
            print("!! %s 读不到两帧以上" % p)
            continue
        ok_res = info["w"] >= MIN_WIDTH
        ok_mot = info["net"] >= MIN_NET_DIFF and info["spread"] >= MIN_SPREAD
        tag = "PASS" if (ok_res and ok_mot) else "FAIL"
        print("%-46s %4dx%-4d %5.1ffps %4d帧 %4.1fs  首末净变化=%5.2f 有变化的帧对=%4.0f%% "
              "meanDiff=%5.2f p90=%5.2f max=%5.2f 变化面积=%4.1f%% 首帧跳变=%5.2f 后续中位=%5.2f  [%s]"
              % (os.path.basename(p), info["w"], info["h"], info["fps"], info["n"],
                 info["dur"], info["net"], info["spread"] * 100,
                 info["mean"], info["p90"], info["max"],
                 info["subj"] * 100, info["jump"], info["tail"], tag))
        if not ok_res:
            print("     - 宽度 %d < %d，别裁切放大" % (info["w"], MIN_WIDTH))
        if not ok_mot:
            if info["net"] < MIN_NET_DIFF:
                print("     - 首末帧只差 %.2f（<%.1f）：从头到尾画面没换过，这片子讲不出一个动作"
                      % (info["net"], MIN_NET_DIFF))
            if info["spread"] < MIN_SPREAD:
                print("     - 只有 %.0f%% 的帧对看得出变化（<%.0f%%）：动一下就定住了"
                      % (info["spread"] * 100, MIN_SPREAD * 100))
        if info["jump"] > 5.0 * max(info["tail"], 0.05) and not ok_mot:
            print("     - 但根因是机位：第 0→1 帧整幅跳了 %.2f，是后续中位差 %.2f 的 %.0f 倍"
                  "＝取景改动在首帧取样之后才生效，剩下全是同一幅静帧"
                  % (info["jump"], info["tail"], info["jump"] / max(1e-6, info["tail"])))
        out = os.path.join(prefix, "shot_%s.png" % os.path.splitext(
            os.path.basename(p))[0].replace("reachable_", ""))
        os.makedirs(prefix, exist_ok=True)
        w_out, h_out = contact_sheet(info, out)[1:]
        print("     静帧 → %s（%dx%d）" % (os.path.relpath(out, prefix + os.sep)
                                          if out.startswith(prefix) else out, w_out, h_out))
        rows.append((os.path.basename(p), info, tag))
    print("\n汇总：%d 条，PASS %d 条" % (len(rows), sum(1 for r in rows if r[2] == "PASS")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "videos_hd",
                  sys.argv[2] if len(sys.argv) > 2 else "figs"))
