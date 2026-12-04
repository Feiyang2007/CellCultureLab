"""把 eval_task_goal --video 出来的原始片子按"物体轨迹投影"裁到动作区并放大，再拼插图。

为什么要这么裁（2026-12-01 本机）：
    固定相机 640x480 全景里，一根 50 mL 管只有十几个像素，逐帧差中位数 0.4，
    肉眼看就是"没动"。上一版按"全画面逐帧差能量"框变化区，结果能量最大的其实是
    机械臂在安定阶段沉下去，把 96 孔板裁到了画面外面。这版改成拿题面里的
    authored_pos / target_xyz 直接投影到像面，框住"物体真的走过的那一段"。
    投影只读 USD（_pxr_env.bootstrap），纯 CPU，不占 GPU。

跑法：python docs/汇报_20261201/make_shot_figs.py
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent.parent
sys.path.insert(0, str(PROJ / "scripts"))
RAW = HERE / "videos_raw"
VID = HERE / "videos"
FIG = HERE / "figs"
SUITE = PROJ / "outputs" / "task_suite" / "tasks_v01.4_seed0.json"
SCENE = PROJ / "assets" / "scenes" / "biolab_main_v09.usda"
CAM = "/World/TaskArea/Helpers/Cameras/Global/global_tube_camera"
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei"]

# 源片子（<mode>_<id>.mp4）→ 交付名 + 图题
JOBS = [
    ("object_02", "reachable_object_02.mp4", "demo_object_02_96孔板取放.mp4",
     "shot_96孔板取放.png", "96 孔板：抬起 → 平移 → 放到实验台面"),
    ("spatial_02", "reachable_spatial_02.mp4", "demo_spatial_02_50mL管换架.mp4",
     "shot_50mL管换架.png", "50 mL 离心管：A 号管架 → B 号管架落槽"),
    ("long_horizon_00", "reachable_long_horizon_00.mp4",
     "demo_long_horizon_00_开盖取管.mp4", "shot_开盖取管.png",
     "计数仪仓盖打开 → 取 1.5 mL 管 → 放进样品托"),
]


def traj_points(task_id):
    """从题面 JSON 里拿这条任务物体真的经过的世界坐标（起点 + 每步落点）。"""
    import json
    d = json.load(open(SUITE, encoding="utf-8"))
    tasks = d["tasks"] if isinstance(d, dict) and "tasks" in d else d
    t = next(x for x in tasks if x["id"] == task_id)
    pts = [i.get("authored_pos") for i in t.get("init", []) if i.get("authored_pos")]
    goal = t.get("goal", {})
    for g in [goal] + list(goal.get("steps") or []):
        if g.get("target_xyz"):
            pts.append(g["target_xyz"])
    return [p for p in pts if p]


def project(pts, cam=CAM):
    """世界坐标 → 该相机的像素坐标（USD 相机沿自己 −Z 看，像面 y 轴朝上）。"""
    import _pxr_env
    _pxr_env.bootstrap()
    from pxr import Gf, Usd, UsdGeom
    stage = Usd.Stage.Open(str(SCENE))
    prim = stage.GetPrimAtPath(cam)
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    view = m.GetInverse()
    fl = float(prim.GetAttribute("focalLength").Get() or 18.1475)
    apw = float(prim.GetAttribute("horizontalApertureSize").Get() or 36.0)
    aph = float(prim.GetAttribute("verticalApertureSize").Get() or 24.0)
    out = []
    for p in pts:
        v = view.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        if v[2] > -0.05:
            continue
        u = (v[0] / -v[2]) * (fl / apw)
        y = (v[1] / -v[2]) * (fl / aph)
        out.append((u, y))          # 归一化像面坐标，-0.5..0.5
    return out


def read(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    cap.release()
    return frames, fps


def box_from_uv(uv, w, h, pad=0.09, min_hw=0.16, max_hw=0.30):
    """归一化像面点 → 像素裁切框（4:3），框住物体真的走过的那一段并尽量放大。

    先在像素空间算再钳位，别在归一化空间做加减——上一版漏了 0.5 的像面中心偏移，
    算出 x0=-270 这种负坐标，cv2 直接把切片裁空。
    """
    if not uv:
        return 0, w, 0, h
    px = [w * (0.5 + u) for u, _ in uv]
    py = [h * (0.5 - v) for _, v in uv]
    cx, cy = (min(px) + max(px)) / 2.0, (min(py) + max(py)) / 2.0
    hw = min(max((max(px) - min(px)) / 2.0 + pad * w, min_hw * w), max_hw * w)
    hh = hw * h / w
    cx = min(max(cx, hw), w - hw)
    cy = min(max(cy, hh), h - hh)
    return (int(cx - hw), int(cx + hw), int(cy - hh), int(cy + hh))


def figure(frames, fps, out_png, title):
    k = 4
    idx = [int(round(i * (len(frames) - 1) / (k - 1))) for i in range(k)]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(cv2.cvtColor(frames[min(i, len(frames) - 1)], cv2.COLOR_BGR2RGB))
        ax.set_title("t = %.1f s" % (min(i, len(frames) - 1) / fps), fontsize=10)
        ax.axis("off")
    fig.suptitle("%s\nIsaac Sim 内实测渲染，%d 帧 / %.0f fps，按物体轨迹裁切放大"
                 % (title, len(frames), fps), fontsize=13)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    VID.mkdir(parents=True, exist_ok=True)
    ok = 0
    for task_id, src_name, demo_name, png, title in JOBS:
        src = RAW / src_name
        if not src.is_file():
            print("!! 没有源片子：", src_name)
            continue
        frames, fps = read(src)
        h, w = frames[0].shape[:2]
        uv = project(traj_points(task_id))
        x0, x1, y0, y1 = box_from_uv(uv, w, h)
        Z = [cv2.resize(f[y0:y1, x0:x1], (640, 480), interpolation=cv2.INTER_LANCZOS4)
             for f in frames]
        vw = cv2.VideoWriter(str(VID / demo_name), cv2.VideoWriter_fourcc(*"mp4v"),
                             max(5.0, fps), (640, 480))
        for f in Z:
            vw.write(f)
        vw.release()
        figure(Z, fps, png, title)
        d = np.abs(cv2.cvtColor(Z[-1], cv2.COLOR_BGR2GRAY).astype(int)
                   - cv2.cvtColor(Z[0], cv2.COLOR_BGR2GRAY).astype(int)).mean()
        print("%-32s 轨迹投影 %d 点 裁区 x[%d-%d] y[%d-%d] 首末帧差 %.2f"
              % (demo_name, len(uv), x0, x1, y0, y1, d))
        ok += 1
    print("成功 %d/%d" % (ok, len(JOBS)))
    return 0 if ok == len(JOBS) else 1


if __name__ == "__main__":
    sys.exit(main())
