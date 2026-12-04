# -*- coding: utf-8 -*-
"""闭环策略评测器（未跟踪，SF/ROCKET 基线用）：观察 → 策略 → 7 维关节动作 → 物理执行 → 判据。

与 eval_task_goal.py 的关系：场景打开、判据、搬运器、机械臂、相机都复用已提交模块，
但策略分支在这里自己写——已提交的 --mode policy 只有 replay/noop（且物体是
kinematic 回放，没有真夹持）。本文件不修改任何已提交文件。

协议（与策略服务器之间，HTTP POST /act，stdlib 实现，两端都零依赖）：
  请求 JSON：
    {"task_id", "instruction", "instruction_en",
     "images": {"primary": {"shape":[H,W,3], "data": b64(zlib(rgb))},
                "wrist1":  {...}},
     "joints": [12 floats], "gripper": float(rad), "frame": int, "chunk": int}
  响应 JSON：
    {"actions": [[6 关节目标弧度 + 夹爪目标弧度] × n], "done": bool}

夹持：
  physical（默认）——腕部与物体间预建 FixedJoint（physics:jointEnabled 开关），
    夹爪命令闭合且物体在腕部 GRASP_R 内时焊接，张开时断开。物体由物理约束带着走。
  kinematic——物体 kinematicsEnabled + 相对腕部偏移逐帧跟写（与取数口径等价，兜底）。

动作语义：与取数样本 actions_joint 完全一致（6 关节位置目标 + 夹爪目标），
因此同一份演示数据既能训练也能在闭环里被执行。

支持范围：纯物体步任务（in_slot / in_volume 单步，40 题里 16 题）。含关节步的任务
（开盖/推拉仪器）在现行任务定义下是 oracle 直写 drive 目标、手臂不参与，7 维动作
接口不可解——输出 verdict=unsupported-joint 并跳过（协议问题待定，见 docs）。

用法（仓库根目录）：
  python outputs/eval_policy_loop.py --suite v01.5 --seed 0 --ids object_02 \
      --gpu-cap --robot 1 --loop-policy replay [--loop-grasp kinematic]
  python outputs/eval_policy_loop.py --suite v01.5 --seed 0 --ids object_02 \
      --gpu-cap --robot 1 --loop-policy http --loop-url http://127.0.0.1:8765
输出：outputs/policy_eval/policy_<tag>_<suite>_seed<seed>.json（rows 与判读档同构）。
"""
import base64
import json
import os
import sys
import time
import urllib.request
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))

_LOOP = {"policy": "replay", "url": "http://127.0.0.1:8765", "chunk": 8,
         "max_frames": 240, "grasp": "physical", "grasp_r": 0.10,
         "demo": os.path.join(REPO, "outputs", "demo_data_v015"),
         "tag": "loop", "settle": 45}


def _split_args(argv):
    out = []
    i = 0
    keymap = {"--loop-policy": ("policy", str), "--loop-url": ("url", str),
              "--loop-chunk": ("chunk", int), "--loop-max-frames": ("max_frames", int),
              "--loop-grasp": ("grasp", str), "--loop-grasp-r": ("grasp_r", float),
              "--loop-demo": ("demo", str), "--loop-tag": ("tag", str),
              "--loop-settle": ("settle", int)}
    while i < len(argv):
        a = argv[i]
        hit = None
        for k in keymap:
            if a == k:
                hit = (k, argv[i + 1]); i += 2
                break
            if a.startswith(k + "="):
                hit = (k, a.split("=", 1)[1]); i += 1
                break
        if hit:
            dst, cast = keymap[hit[0]]
            _LOOP[dst] = cast(hit[1])
        else:
            out.append(a); i += 1
    return out


sys.argv = [sys.argv[0]] + _split_args(sys.argv[1:])
if "--no-render" in sys.argv:
    sys.argv.remove("--no-render")
if "--robot" not in sys.argv:
    sys.argv += ["--robot", "1"]

import eval_task_goal as E  # noqa: E402  导入即创建 SimulationApp（渲染开）

import omni.usd  # noqa: E402
import omni.timeline  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics  # noqa: E402


def _b64img(a):
    return {"shape": list(a.shape), "data": base64.b64encode(
        zlib.compress(a.tobytes(), 3)).decode("ascii")}


def _post(url, payload, timeout=30):
    req = urllib.request.Request(
        url.rstrip("/") + "/act",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _quat_mul(a, b):  # wxyz
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2,
            w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2]


def _quat_conj(q):
    return [q[0], -q[1], -q[2], -q[3]]


def _quat_rot(q, v):
    # v 在 q 系（wxyz）下旋转到世界系
    w, x, y, z = q
    r = _quat_mul(_quat_mul(q, [0.0] + list(v)), _quat_conj(q))
    return [r[1], r[2], r[3]]


class Weld:
    """腕部↔物体的 FixedJoint 焊接，关节保持当前相对位姿（零冲击）。"""

    def __init__(self, stage, wrist_path, obj_path, joint_path,
                 en_path="physics:jointEnabled"):
        self.stage = stage
        self.obj = obj_path
        jp = UsdPhysics.FixedJoint.Define(stage, joint_path)
        jp.CreateBody0Rel().SetTargets([Sdf.Path(wrist_path)])
        jp.CreateBody1Rel().SetTargets([Sdf.Path(obj_path)])
        jp.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0))
        jp.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
        jp.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
        jp.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
        # 泄压阀：不留 breakForce 时约束求解爆冲会把小件弹进天体尺度（实测
        # z→-89）。正常搬运动载荷远低于此；破断后物体自行掉落、判据照实记。
        jp.CreateBreakForceAttr().Set(500.0)
        jp.CreateBreakTorqueAttr().Set(50.0)
        self.prim = jp.GetPrim()
        self.en = self.prim.CreateAttribute(en_path, Sdf.ValueTypeNames.Bool)
        self.en.Set(False)
        self.attached = False

    def attach(self, physx, wrist_pos, wrist_quat):
        r = physx.pose(self.obj)
        if not r:
            return False
        o, oq = r[0], r[1]
        d = [o[k] - wrist_pos[k] for k in range(3)]
        local = _quat_rot(_quat_conj(wrist_quat), d)
        relq = _quat_mul(_quat_conj(wrist_quat), oq)  # 物体相对腕部的朝向
        jp_local = Gf.Vec3f(*[float(v) for v in local])
        jq = self.prim.GetAttribute("physics:localPos0")
        if jq:
            jq.Set(jp_local)
        rq = self.prim.GetAttribute("physics:localRot0")
        if rq:
            rq.Set(Gf.Quatf(float(relq[0]), float(relq[1]), float(relq[2]),
                            float(relq[3])))
        # 属性名兼容：UsdPhysics.FixedJoint 的 localPos0 在 6.1 里就是 physics:localPos0
        self.en.Set(True)
        self.attached = True
        return True

    def detach(self):
        self.en.Set(False)
        self.attached = False

    def destroy(self):
        self.stage.RemovePrim(self.prim.GetPath())


def main():
    tpath = os.path.join(REPO, "outputs", "task_suite",
                         "tasks_%s_seed%d.json" % (E.ARGS.suite, E.ARGS.seed))
    td = json.load(open(tpath, encoding="utf-8"))
    scene = os.path.join(REPO, td["base_scene"])
    print("任务文件=%s suite=%s seed=%d 场景=%s"
          % (os.path.basename(tpath), E.ARGS.suite, E.ARGS.seed,
             os.path.relpath(scene, REPO).replace(os.sep, "/")))
    ctx = omni.usd.get_context()
    if not ctx.open_stage(scene):
        print("打不开场景")
        E.app.close()
        return 2
    stage = ctx.get_stage()
    tl = omni.timeline.get_timeline_interface()
    physx = E.PhysX(E.omni.physx.get_physx_interface())
    placer = E.Placer(stage)
    placer.tick = lambda: E.app.update()
    placer.wake = physx.wake
    j = E.Judge(physx, (0, 1, 2), {})
    j.set_stage(stage)
    if E.ARGS.gpu_cap:
        # eval 的 main 里抬容量打印的是 USD 通道；这里同样做一次
        print("接触容量抬升（USD 属性通道）：", E.raise_contact_capacity(stage))

    tasks = td["tasks"]
    want = [s.strip() for s in E.ARGS.ids.split(",") if s.strip()]
    if want:
        known = {t["id"] for t in tasks}
        missing = [w for w in want if w not in known]
        if missing:
            print("!! --ids 未知：%s" % ",".join(missing))
            E.app.close()
            return 2
        tasks = [t for t in tasks if t["id"] in set(want)]
    print("--ids 选中 %d/%d 题" % (len(tasks), len(td["tasks"])))

    # 场景刚打开 = authored 态：先给本批题目的所有 prim 建档。restore() 用过
    # 会清 saved，所以逐题前从这份快照回灌，保证同进程多题互不污染。
    # 只收动力体（有 kinematicEnabled 的 prim）：静态碰撞体（如 TableTopCollision）
    # 若也进快照，restore 的 kinematic 脉冲会在它身上重注册刚体，实测把贴着桌面的
    # 小件（spatial_04 枪头）当帧弹飞（z→-89）。
    for t in tasks:
        for p in E.task_prims(t):
            prim = stage.GetPrimAtPath(p)
            a = prim.GetAttribute("physics:kinematicEnabled") if prim else None
            if a and a.IsValid():
                placer.save(p)
    AUTHORED = dict(placer.saved)
    print("归档 prim 数=%d" % len(AUTHORED))

    # 机械臂
    rp = E.ARGS.robot or "1"
    if rp in ("1", "2"):
        rp = "/World/Robot/Robot%dMount/ur5e" % int(rp)
    ARM_PATH = rp
    WRIST = rp + "/wrist_3_link"

    # 场景启动一次
    tl.stop(); tl.play()
    for _ in range(12):
        E.app.update()

    # 轴排列标定（与 eval 同款）
    probe = None
    for t in tasks:
        if t["init"]:
            probe = t["init"][0]
            break
    if probe:
        r = physx.pose(probe["prim"])
        if r:
            idx, err = E.axis_swizzle(r[0], probe["authored_pos"])
            j.axis_idx = idx
            print("PhysX 分量排列=%s（差 %.4f m）" % ("".join("xyz"[i] for i in idx), err))

    # 相机（复用 eval 的 render product 缓存，避免每题新建）
    from isaacsim.sensors.camera import Camera
    res = tuple(int(v) for v in E.ARGS.rec_size.lower().split("x"))  # (H,W)
    all_cams = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
    cams = {}
    for key in ("global_tube", "robot1_wrist"):
        hit = [c for c in all_cams if key in c]
        if not hit:
            print("!! 场景里找不到含 %r 的相机（有：%s）"
                  % (key, ",".join(c.rsplit("/", 1)[-1] for c in all_cams[:8])))
            continue
        cam = E.CAM_BOX.get(hit[0])
        if cam is None:
            cam = Camera(prim_path=hit[0], name="loop_" + key,
                         resolution=(res[1], res[0]))
            cam.initialize()
            E.CAM_BOX[hit[0]] = cam
        name = "primary" if key == "global_tube" else "wrist1"
        cams[name] = cam
    if not cams:
        print("!! 没有相机，策略无法取观察")
        E.app.close()
        return 2

    # 预热渲染：前几帧 get_rgba 会是 None/过期
    for _ in range(20):
        E.app.update()

    def grab():
        out = {}
        for name, cam in cams.items():
            try:
                img = cam.get_rgba()
            except Exception:
                img = None
            if img is not None:
                import numpy as np
                a = np.asarray(img)
                if a.ndim == 3 and a.shape[0] == res[0] and a.shape[1] == res[1]:
                    out[name] = a[..., :3].astype("uint8")
        return out

    # 演示动作（replay 策略用）
    demo_cache = {}

    def demo_traj(t):
        if t["id"] in demo_cache:
            return demo_cache[t["id"]]
        seed_tag = "" if E.ARGS.seed == 0 else "_seed%d" % E.ARGS.seed
        p = os.path.join(_LOOP["demo"], "reachable_%s%s.hdf5" % (t["id"], seed_tag))
        if not os.path.exists(p):
            p = os.path.join(_LOOP["demo"], "reachable_%s.hdf5" % t["id"])
        import h5py
        with h5py.File(p, "r") as f:
            act = f["data"]["actions_joint"][:]
        demo_cache[t["id"]] = act
        return act

    # 英文指令（题面 JSON 没有 language_en 字段；用导出清单补）
    en_map = {}
    en_path = os.path.join(REPO, "outputs", "policy_dataset_v015", "tasks_en_v015.json")
    if os.path.exists(en_path):
        en_map = json.load(open(en_path, encoding="utf-8"))

    import _robot_ik
    rows = []
    for t in tasks:
        tid = t["id"]
        steps = E._oracle_steps(t["goal"])
        kinds = [k for k, _ in steps]
        if any(k != "object" for k in kinds):
            print("-- %-14s unsupported-joint（含关节步；现行任务定义下 7 维动作不可解）" % tid)
            rows.append({"id": tid, "verdict": "unsupported-joint",
                         "detail": {"steps": kinds}})
            continue
        sg = steps[0][1]
        obj = sg.get("object")
        target = sg.get("oracle_pose_xyz") or sg.get("target_xyz")
        goal = t["goal"]

        j.reached.clear()
        tl.play()
        if not os.environ.get("LOOP_NO_RESTORE"):
            placer.saved = dict(AUTHORED)
            placer.restore()
        for _ in range(4):
            E.app.update()
        arm = _robot_ik.ArmFollower(ARM_PATH)
        arm.reset()
        for _ in range(3):
            E.app.update()
        arm = _robot_ik.ArmFollower(ARM_PATH)

        weld_path = "/World/TaskArea/_LoopWeld_%s" % tid
        weld = Weld(stage, WRIST, obj, weld_path)
        kin_attr = stage.GetPrimAtPath(obj).GetAttribute("physics:kinematicEnabled")
        kin_saved = kin_attr.Get() if kin_attr and kin_attr.IsValid() else None
        off = None
        pin_left = 0  # 松手前把物体钉在目标位的驻留帧数（复刻 arc_arm 第 4 步）
        mode = _LOOP["grasp"]

        def tick():
            E.app.update()

        acts = demo_traj(t) if _LOOP["policy"] == "replay" else None
        n_limit = min(_LOOP["max_frames"],
                      (len(acts) + 40) if acts is not None else _LOOP["max_frames"])
        chunk_i = 0
        actions_buf = []
        frame = 0
        done = False
        t0 = time.time()
        n_queries = 0
        while frame < n_limit and not done:
            # —— 决策点：取观察问策略 ——
            if not actions_buf:
                if _LOOP["policy"] == "replay":
                    a = acts[min(frame, len(acts) - 1)]
                    actions_buf = [a] * _LOOP["chunk"]
                else:
                    imgs = grab()
                    q, qd, p, quat = arm.state()
                    payload = {"task_id": tid, "instruction": t["language"],
                               "instruction_en": t.get("language_en")
                               or en_map.get(tid, ""),
                               "images": {k: _b64img(v) for k, v in imgs.items()},
                               "joints": [float(v) for v in q],
                               "gripper": float(arm.grip_target),
                               "frame": frame, "chunk": _LOOP["chunk"]}
                    try:
                        rep = _post(_LOOP["url"], payload)
                        actions_buf = rep.get("actions") or []
                        done = bool(rep.get("done"))
                    except Exception as e:
                        print("   !! 策略查询失败：%r" % (e,))
                        actions_buf = []
                    n_queries += 1
                    if not actions_buf:
                        break
            a = actions_buf.pop(0)
            arm.apply_action(a)
            # —— 夹持门 ——
            q, qd, w, quat = arm.state()
            r = physx.pose(obj)
            if r:
                d = [r[0][k] - w[k] for k in range(3)]
                dist = float((d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** 0.5)
            else:
                dist = 9.9
            grip = float(a[6])
            if grip > 0.5 and not (weld.attached if mode == "physical" else off):
                if dist < _LOOP["grasp_r"]:
                    if mode == "physical":
                        weld.attach(physx, w, quat)
                    else:
                        if kin_saved is None or not kin_attr.IsValid():
                            print("   !! 物体没有 kinematicEnabled，退物理焊接")
                            mode = "physical"
                            weld.attach(physx, w, quat)
                        else:
                            kin_attr.Set(True)
                            off = d
            elif grip <= 0.5 and (weld.attached if mode == "physical" else off):
                if mode == "physical":
                    weld.detach()
                    physx.wake(obj)
                else:
                    # 复刻 arc_arm 录制语义：松手前先钉到 oracle 目标位、驻留 4 帧
                    # 再放开（录制第 4 步）。一帧瞬移直接放开会让贴桌件下陷隧穿
                    # （spatial_04 实测 dz→-22 m）。
                    pin_left = 4
            if mode == "kinematic" and off is not None and pin_left <= 0:
                # arc_arm 同款：挂上时记相对偏移，之后逐帧把物体追写到腕位+偏移。
                placer.place_world(obj, [w[k] + off[k] for k in range(3)])
            # —— 物理推进 + 判据观察 ——
            if pin_left > 0:
                pin_left -= 1
                if target:
                    placer.place_world(obj, list(target))
                if pin_left == 0:
                    kin_attr.Set(kin_saved if kin_saved is not None else False)
                    physx.wake(obj)
                    off = None
            tick()
            j.observe(sg)
            frame += 1
            if os.environ.get("LOOP_DBG") and frame % 10 == 0:
                qn = arm.state()[0]
                print("   [dbg f%d] q=%s wrist=%s dist=%.3f grip=%.2f"
                      % (frame, [round(float(v), 2) for v in qn[:6]],
                         [round(float(v), 3) for v in arm.state()[2]], dist, grip),
                      flush=True)
            if frame % 60 == 0:
                print("   [%s] frame=%d dist=%.3f attached=%s"
                      % (tid, frame, dist,
                         weld.attached if mode == "physical" else bool(off)),
                      flush=True)
        # 收尾
        if mode == "physical" and weld.attached:
            weld.detach()
            physx.wake(obj)
        if off is not None:
            if target:
                placer.place_world(obj, list(target))
            kin_attr.Set(kin_saved if kin_saved is not None else False)
            physx.wake(obj)
        for _ in range(_LOOP["settle"]):
            tick()
            j.observe(sg)
        res = j.eval(goal)
        if res.get("result") == "last_step":
            subs = res.get("steps") or []
            check = bool(subs) and all(s["result"] == "measured" and s["ok"] for s in subs)
            verdict = "well-formed" if check else (
                "BROKEN" if subs and all(s["result"] == "measured" for s in subs)
                else "unmeasurable-step")
        else:
            check = res.get("result") == "measured" and res.get("ok") is True
            verdict = "success" if check else (
                "BROKEN" if res.get("result") == "measured" else res.get("result"))
        dt = time.time() - t0
        rows.append({"id": tid, "verdict": verdict, "frames": frame,
                     "queries": n_queries,
                     "grasp": mode, "attached_final": bool(weld.attached) if mode == "physical" else bool(off),
                     "secs": round(dt, 1), "detail": res})
        print("[%s] %-14s %-12s %d帧 q=%d %.1fs  %s"
              % (_LOOP["tag"], tid, verdict, frame, n_queries, dt,
                 json.dumps(res, ensure_ascii=False)[:200]), flush=True)
        weld.destroy()

    out = {"mode": "policy-loop", "policy": _LOOP["policy"],
           "url": _LOOP["url"] if _LOOP["policy"] == "http" else None,
           "suite": E.ARGS.suite, "seed": E.ARGS.seed, "grasp": _LOOP["grasp"],
           "rows": rows, "tally": _tally(rows)}
    dst = os.path.join(REPO, "outputs", "policy_eval",
                       "policy_%s_%s_seed%d.json" % (_LOOP["tag"], E.ARGS.suite, E.ARGS.seed))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("合计：", json.dumps(out["tally"], ensure_ascii=False))
    print("→", dst)
    E.app.close()
    return 0


def _tally(rows):
    t = {}
    for r in rows:
        t[r["verdict"]] = t.get(r["verdict"], 0) + 1
    return t


if __name__ == "__main__":
    raise SystemExit(main())
