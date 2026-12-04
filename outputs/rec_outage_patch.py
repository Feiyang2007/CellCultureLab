# -*- coding: utf-8 -*-
"""取数补丁（未提交，未跟踪文件）：关节步 tl.stop→写 drive→tl.play 之后，
get_rigidbody_transformation 会有 ~4 帧全列读空窗。原版 Recorder：
  ① 前 5 帧投票撞上空窗 → 所有列被误筛，样本丢失（spatial_00 就是这样丢的）；
  ② decided 之后的空窗帧会写 [0,0,0] 进 obs/agent_pos 和 actions——毒样本。
这里在 Recorder.step 外面加一层保护：全列读不到 = PhysX 视图空窗，整帧跳过
（不投票、不落盘、不推 i，相机/机器人列保持对齐）。不改已提交文件。

另外两处录制模式专属修复（判读不受影响）：
  ③ stop 后 pump 6 帧再写 drive（否则 door 目标被丢，首步 angle=0.0）；
  ④ stop 期间按"最后播放帧读到的位姿"把所有任务物体写回 USD（REC_NO_REPLACE
     可关）——录制模式下 stop→play 会把已搬运物体打回作者位（lh_04 步2 实测：
     i=60 USD z=1.0777 → i=65 已回作者位；前后各空推 30/40 帧均无效，判读
     模式不出现）。写回位姿取自已结算的静止态，play 重建后与判读侧等价，
     stop 前从没动过的物体写回即无操作。

用法同 eval_task_goal.py，只是入口换成本文件：
  python outputs/rec_outage_patch.py --mode reachable ... --record ...
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.argv[0] = os.path.join(REPO, "scripts", "eval_task_goal.py")

import eval_task_goal as E  # noqa: E402
import _robot_ik  # noqa: E402

_orig_step = E.Recorder.step
_LAST_REC = [None]
_orig_rec_init = E.Recorder.__init__


def _rec_init(self, *a, **k):
    _orig_rec_init(self, *a, **k)
    _LAST_REC[0] = self


E.Recorder.__init__ = _rec_init


def step(self, physx):
    self._physx = physx
    if os.environ.get("REC_DBG_USD") and self.i % 5 == 0:
        for p in self.watch:
            prim = self.stage.GetPrimAtPath(p)
            a = prim.GetAttribute("xformOp:translate") if prim else None
            if a and a.Get() is not None:
                print("[dbg-usd] i=%d %-24s usd=%s" % (
                    self.i, p.rsplit("/", 1)[-1],
                    tuple(round(float(v), 4) for v in a.Get())), flush=True)
    prims = self.watch
    if prims:
        poses = {p: physx.pose(p) for p in prims}
        if all(v is None for v in poses.values()):
            if not self.decided:
                self._outage_skips = getattr(self, "_outage_skips", 0) + 1
                if self._outage_skips >= 240:
                    # ~4 s 都恢复不了就不是空窗了，交回原逻辑走误筛/报错路径
                    return _orig_step(self, physx)
            return
        lp = getattr(self, "_last_pose", None)
        if lp is None:
            lp = self._last_pose = {}
        for p, v in poses.items():
            if v is not None:
                lp[p] = tuple(float(x) for x in v[0])
    return _orig_step(self, physx)


E.Recorder.step = step

# 同一空窗里 articulation 的 get_joint_positions 会返回空/短数组，
# Recorder 逐帧 append 后在 save 里 np.asarray 直接炸（spatial_00 实测
# 104 帧 inhomogeneous）。state() 原本只兜底 link transforms，这里把
# 关节读数也兜底：坏读数沿用上一帧好读数（与 link 回退同一哲学）。
_orig_state = _robot_ik.ArmFollower.state


def state(self):
    import numpy as _np
    try:
        q, qd, p, quat = _orig_state(self)
        q = _np.asarray(q, dtype=_np.float64).reshape(-1)
        qd = _np.asarray(qd, dtype=_np.float64).reshape(-1)
        if q.size != self.n_dof or qd.size != self.n_dof:
            raise ValueError("short joint read %d/%d" % (q.size, qd.size))
        self._last_good = (q, qd, p, quat)
        return self._last_good
    except Exception:
        lg = getattr(self, "_last_good", None)
        if lg is None:
            raise
        return lg


_robot_ik.ArmFollower.state = state

# runner 在停表期（eval line 1782）就先建一次 ArmFollower：那次初始化会让
# PhysX 以 16 链解析机器人——fixed-joint 的 fingertip 子 link 被并进
# inner_finger，之后 tl.play() 重建拿到的还是同一 articulation（18 链变不
# 回来；smoke7 KeyError 'left_fingertip' 实证，停表期裸建则是直接崩）。
# 改为延迟实例化：首个真实使用（play 后的 reset/step）才创建，让首次解析
# 落在物理运行态（probe34a：play 后首建 = 18 链含 fingertip）。
_AF_real = _robot_ik.ArmFollower


class _ArmFollowerDeferred(object):
    def __init__(self, *a, **k):
        self._af_args = (a, k)
        self._af_real = None

    def _af(self):
        if self._af_real is None:
            a, k = self._af_args
            self._af_real = _AF_real(*a, **k)
        return self._af_real

    def __getattr__(self, n):
        return getattr(self._af(), n)


_robot_ik.ArmFollower = _ArmFollowerDeferred

# 关节步 tl.stop() 是异步的：stop 后立刻写 drive targetPosition 会落在
# "仍在播放"的窗口里，目标被丢（lh_04 首步开门实测 angle=0.0 两次复现；
# eval 其它 stop 路径都是 stop 后再 pump 6 帧，唯独关节步这条没有）。
# tl 是 main() 里的局部变量 patch 不到，改包 _oracle_drive——调用点正好在
# tl.stop() 与 tl.play() 之间，写目标前先推 6 帧等 stop 落地（物理暂停，
# 多跑无副作用）。
_orig_drive = E._oracle_drive


_STOP_PUMP = int(os.environ.get("REC_STOP_PUMP", "6"))
_REPLACE_AT_STOP = (not os.environ.get("REC_NO_REPLACE")
                    and os.environ.get("REC_REPLACE_AT_STOP", "1") != "0")


def _oracle_drive(placer, goal):
    for _ in range(_STOP_PUMP):
        E.app.update()
    if _REPLACE_AT_STOP and _LAST_REC[0] is not None:
        # 录制模式下 stop→play 会把已搬运物体打回作者位（lh_04 步2 实测：
        # i=60 USD z=1.0777 → i=65 已是作者 (-1.22,0.56,0.9567)，判读模式没有）。
        # stop 期间按"最后播放帧读到的位姿"把物体写回 USD，play 重建时带回。
        # 位姿取自已结算的静止态，与判读侧 stop→play 的自然保留等价。
        for p, xyz in getattr(_LAST_REC[0], "_last_pose", {}).items():
            e = E.Placer.place_world(placer, p, xyz)
            print("[rep] %-24s -> %s%s" % (
                p.rsplit("/", 1)[-1], tuple(round(v, 4) for v in xyz),
                "" if not e else "  ERR %s" % e), flush=True)
    return _orig_drive(placer, goal)


E._oracle_drive = _oracle_drive

# 反向探针：回卷若发生在 stop 的时刻（USD 写回队列在 stop 被丢弃），
# 那么在播放中先多推几帧把队列排干再 stop，物体应保住。
_PRE_STOP = int(os.environ.get("REC_PRE_STOP_PUMP", "0"))
if _PRE_STOP:
    try:
        import omni.timeline as _otl
        _cls = type(_otl.get_timeline_interface())
        _orig_cls_stop = _cls.stop

        def _pumped_stop(self):
            for _ in range(_PRE_STOP):
                E.app.update()
            return _orig_cls_stop(self)

        _cls.stop = _pumped_stop
        print("[pre-stop] timeline.stop 前 pump %d 帧" % _PRE_STOP, flush=True)
    except Exception as _e:
        print("[pre-stop] 打补丁失败 %r" % (_e,), flush=True)

if os.environ.get("REC_DBG_USD"):
    # 诊断：save 时把 watch prim 的 USD translate 与 PhysX 读数并排打出来。
    # USD=目标区 + PhysX=作者位 → 读层/视图问题；USD=作者位 → 有东西写了回去。
    _orig_save = E.Recorder.save

    def _save(self, path, meta):
        try:
            for p in self.watch:
                prim = self.stage.GetPrimAtPath(p)
                a = prim.GetAttribute("xformOp:translate") if prim else None
                usd = tuple(round(float(v), 4) for v in a.Get()) if a and a.Get() else None
                px = self._physx.pose(p) if hasattr(self, "_physx") else None
                pxs = tuple(round(v, 4) for v in px[0]) if px else None
                print("[dbg-usd] %-70s usd=%s px=%s" % (p.rsplit("/", 1)[-1], usd, pxs),
                      flush=True)
        except Exception as e:
            print("[dbg-usd] err %r" % (e,), flush=True)
        return _orig_save(self, path, meta)

    E.Recorder.save = _save

# BBox 辅助：CONV 焊接教师与官方爪物理教师（straddle/push 分支）共用。
# 原先只定义在 REC_ARM_CONV 块内，只开 REC_ARM_GRASP 时 straddle/push
# 分支 NameError（2026-12-03 全量批 4 件 no-sample 实锤）。
from pxr import Usd as _Usd, UsdGeom as _UsdGeom


def _extent_along(stage, path, u):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    cache = _UsdGeom.BBoxCache(_Usd.TimeCode.Default(),
                               [_UsdGeom.Tokens.default_])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    mn, mx = r.GetMin(), r.GetMax()
    lo, hi = 1e9, -1e9
    for cx in (mn[0], mx[0]):
        for cy in (mn[1], mx[1]):
            for cz in (mn[2], mx[2]):
                d = cx * u[0] + cy * u[1] + cz * u[2]
                lo, hi = min(lo, d), max(hi, d)
    return float(hi - lo)


def _bbox_top(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    cache = _UsdGeom.BBoxCache(_Usd.TimeCode.Default(),
                               [_UsdGeom.Tokens.default_])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return float(r.GetMax()[2])


def _bbox_bot(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    cache = _UsdGeom.BBoxCache(_Usd.TimeCode.Default(),
                               [_UsdGeom.Tokens.default_])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return float(r.GetMin()[2])


def _bbox_center(stage, path):
    # 世界 bbox 中心（动态刚体的 USD 世界变换是陈旧快照，只可用作起步
    # 位姿的近似；推挡用它拿"原点→几何中心"偏移，运转期用 physx 位姿合成）
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    cache = _UsdGeom.BBoxCache(_Usd.TimeCode.Default(),
                               [_UsdGeom.Tokens.default_])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return _np.array([0.5 * (r.GetMin()[i] + r.GetMax()[i]) for i in range(3)],
                     dtype=_np.float64)


if os.environ.get("REC_NO_CAM"):
    # 诊断开关：不建任何 Camera（REC 照建、逐帧读位姿照跑），
    # 用来二分"相机/RTX render product 是否污染 PhysX 视图"。
    sys.argv = [a for a in sys.argv if not a.startswith("--cams")]
    E.ARGS.cams = ""
    E.ARGS.cam = ""
    E.REC_CAMS = None

if os.environ.get("REC_ARM_CONV"):
    # 运动学回退 v2：旧实现把物体钉在"腕部+悬停偏移"上（物体悬在指尖外
    # 6–15cm、钉点随腕漂移），成片里就是"夹爪与物体分离/物体自己飘/端态
    # 错开"。v2 复用 _GraspCtx 的垫几何，走与物理教师同构的空间流程：
    # 瞬移 Q_HOVER → 顶面射线定顶高 → 面心伺服到物体 xy → 张开（0.82）
    # 降到锚点（straddle=顶下 12mm / edge=顶上 2.5mm / top=贴上 0.8mm）
    # → 合到 物体宽+4mm（top 模式合到 0）→ 物体焊到夹爪中轴 fc（off=obj−fc
    # 冻结）→ 慢速提升/横移/下放（每 tick ≤0.8mm）→ 开爪停留 20 帧
    # → 垂直撤离 60mm。物体全程在两指之间，释放构图清楚。
    import math as _math

    def _arc_arm_conv(self, path, xyz, frames, lift, arm, hover, approach=12):
        if "_GraspCtx" not in globals():
            print("[grasp] FATAL 无 _GraspCtx（需 REC_ARM_GRASP=1）", flush=True)
            return "无 _GraspCtx"
        name = path.rsplit("/", 1)[-1]
        P = _GRASP_PLANS.get(path) or {}
        weld = P.get("weld", "straddle")
        G = _GraspCtx(self, arm)
        tick = G.tick
        op0 = G.obj_pose(path)
        if op0 is None:
            return "物体读不到位姿"
        hp, hit_top = _ray((op0[0], op0[1], 1.60), (0, 0, -1), 1.0)
        top_z = float(hit_top[2]) if hit_top is not None else op0[2] + 0.012
        if hp and hp.startswith("/World/Robot"):
            top_z = op0[2] + 0.012
        gx, gy = op0[0], op0[1]
        if hit_top is not None and not (hp or "").startswith("/World/Robot"):
            gx, gy = float(hit_top[0]), float(hit_top[1])
        # 开口容器（试剂槽）射线会穿口打到内底，顶高以包围盒顶面为准
        bt = _bbox_top(self.stage, path)
        if bt is not None and bt > top_z:
            top_z = bt

        # 瞬移 Q_HOVER（与物理教师同款瞬时写位，避免扫掠）
        qh = _np.array(_Q_HOVER, dtype=_np.float64)
        G.art.set_joint_positions(qh.reshape(1, -1))
        G.art.set_joint_position_targets(qh.reshape(1, -1))
        for _ in range(20):
            tick()
        q, qd, wt, wq = G.arm.state()
        wt = wt.copy()
        width = _extent_along(self.stage, path, G.face_geom()[2])
        if width is None or width < 0.002:
            return "宽度测量失败"
        if weld == "top":
            pad_z = top_z + 0.0008
            close_fj = 0.0
        elif weld == "edge":
            pad_z = top_z + 0.0025
            close_fj = _fj_for_gap(width + 0.004)
        else:
            pad_z = top_z - float(P.get("weld_depth", 0.010))
            close_fj = _fj_for_gap(width + 0.004)
        print("[grasp] CONV %-16s weld=%-8s top_z=%.4f width=%.4f pad_z=%.4f "
              "close_fj=%.3f" % (name, weld, top_z, width, pad_z, close_fj),
              flush=True)

        def _pad_z():
            return min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))

        # 1) 开爪悬停到 (gx,gy, 顶上 60mm)
        for k in range(180):
            fcc, _, _, _ = G.face_geom()
            ex = gx - fcc[0]
            ey = gy - fcc[1]
            ez = (top_z + 0.06) - _pad_z()
            wt[0] += float(_np.clip(0.5 * ex, -0.004, 0.004))
            wt[1] += float(_np.clip(0.5 * ey, -0.004, 0.004))
            wt[2] += float(_np.clip(0.5 * ez, -0.004, 0.004))
            G.arm.step(wt, 0.82)
            tick()
            if (k > 30 and abs(ex) < 0.0015 and abs(ey) < 0.0015
                    and abs(ez) < 0.0015):
                break
        print("[grasp] STAGE convhover iters=%d fc=%s padz=%.4f" % (
            k, _np.round(G.face_geom()[0], 4), _pad_z()), flush=True)

        # 2) 开爪下降到锚点
        n = 0
        for n in range(260):
            fcc, _, _, _ = G.face_geom()
            ex = gx - fcc[0]
            ey = gy - fcc[1]
            ez = pad_z - _pad_z()
            if (abs(ez) < 0.0008 and abs(ex) < 0.0012 and abs(ey) < 0.0012):
                break
            wt[0] += float(_np.clip(0.5 * ex, -0.003, 0.003))
            wt[1] += float(_np.clip(0.5 * ey, -0.003, 0.003))
            wt[2] += float(_np.clip(0.5 * ez, -0.0025, 0.0025))
            G.arm.step(wt, 0.82)
            tick()
        print("[grasp] STAGE convdesc iters=%d padz=%.4f fc=%s" % (
            n, _pad_z(), _np.round(G.face_geom()[0], 4)), flush=True)

        # 3) 合爪到物体宽（straddle/edge）或合拢（top）
        for i in range(36):
            G.arm.step(wt, 0.82 + (close_fj - 0.82) * (i + 1) / 36.0)
            tick()
        for _ in range(8):
            G.arm.step(wt, close_fj)
            tick()
        fc1, gap1, _, _ = G.face_geom()
        opc = G.obj_pose(path)
        off = (opc - fc1)
        prim = self.stage.GetPrimAtPath(path)
        kin = prim.GetAttribute("physics:kinematicEnabled")
        if not kin or not kin.IsValid():
            return "没有 physics:kinematicEnabled"
        if path not in self.placer.saved_kin:
            self.placer.saved_kin[path] = kin.Get()
        kin.Set(True)
        self.physx.wake(path)
        print("[grasp] STAGE weld mode=%s fc=%s off=%s gap=%.4f width=%.4f "
              "slack=%.4f" % (weld, _np.round(fc1, 4), _np.round(off, 4),
                              gap1, width, gap1 - width), flush=True)

        # 4) 慢速提升
        lift_h = max(float(P.get("weld_lift", 0.06)), 0.05)
        for i in range(1, 91):
            wt[2] += lift_h / 90.0
            G.arm.step(wt, close_fj)
            self.placer.place_world(path, list(G.face_geom()[0] + off))
            tick()
        op1 = G.obj_pose(path)
        print("[grasp] STAGE lift obj=%s dz=%+.4f" % (
            _np.round(op1, 4), op1[2] - op0[2]), flush=True)

        # 5) 慢速横移到目标上方，再下放到目标（fc 目标 = xyz − off）
        tg = _np.asarray(xyz, dtype=_np.float64) - off
        for i in range(600):
            fcc, _, _, _ = G.face_geom()
            ex = tg[0] - fcc[0]
            ey = tg[1] - fcc[1]
            if abs(ex) < 0.0015 and abs(ey) < 0.0015:
                break
            wt[0] += float(_np.clip(0.5 * ex, -0.0008, 0.0008))
            wt[1] += float(_np.clip(0.5 * ey, -0.0008, 0.0008))
            G.arm.step(wt, close_fj)
            self.placer.place_world(path, list(G.face_geom()[0] + off))
            tick()
        for i in range(300):
            fcc, _, _, _ = G.face_geom()
            ez = tg[2] - fcc[2]
            ex = tg[0] - fcc[0]
            ey = tg[1] - fcc[1]
            if abs(ez) < 0.0012 and abs(ex) < 0.0015 and abs(ey) < 0.0015:
                break
            wt[0] += float(_np.clip(0.5 * ex, -0.0008, 0.0008))
            wt[1] += float(_np.clip(0.5 * ey, -0.0008, 0.0008))
            wt[2] += float(_np.clip(0.5 * ez, -0.0008, 0.0008))
            G.arm.step(wt, close_fj)
            self.placer.place_world(path, list(G.face_geom()[0] + off))
            tick()
            if i % 10 == 0:
                print("[grasp]   pdesc %3d fcz=%.4f objz=%.4f ez=%+.4f "
                      "ztgt=%.4f" % (i, fcc[2], G.obj_pose(path)[2], ez,
                                     tg[2]), flush=True)
        print("[grasp] STAGE place obj=%s target=%s" % (
            _np.round(G.obj_pose(path), 4), _np.round(xyz, 4)), flush=True)

        # 6) 开爪 → 停留 20 帧 → 解除焊接 → 垂直撤离。
        #    face_geom 面心 z 随开合漂移 ~±12mm（闭合→张开时 fcz 掉 ~14mm），
        #    释放段若继续 place_world(fc+off) 会把物体拖到落点下 12mm——
        #    dish/well 薄壳深穿透被 PhysX 向下排出→穿台坠落（ten轮 BROKEN）。
        #    故开爪段物体直接钉在落点 xyz（与旧版 conv 一致的释放口径）。
        for i in range(40):
            G.arm.step(wt, close_fj + (0.82 - close_fj) * (i + 1) / 40.0)
            self.placer.place_world(path, list(xyz))
            tick()
            if i % 10 == 0:
                print("[grasp]   open %3d fcz=%.4f objz=%.4f" % (
                    i, G.face_geom()[0][2], G.obj_pose(path)[2]), flush=True)
        for _ in range(20):
            G.arm.step(wt, 0.82)
            self.placer.place_world(path, list(xyz))
            tick()
        print("[grasp]   preunweld fcz=%.4f objz=%.4f" % (
            G.face_geom()[0][2], G.obj_pose(path)[2]), flush=True)
        kin.Set(False)
        self.physx.wake(path)
        for i in range(60):
            wt[2] += 0.06 / 60.0
            G.arm.step(wt, 0.82)
            tick()
            if i % 10 == 0:
                print("[grasp]   retreat %3d objz=%.4f" % (
                    i, G.obj_pose(path)[2]), flush=True)
        opf = G.obj_pose(path)
        print("[grasp] DONE %-20s fj_block=0.0000 obj_final=%s dz_total=%+.4f "
              "weld=%s" % (name, _np.round(opf, 4), opf[2] - op0[2], weld),
              flush=True)
        return None

    E.Mover.arc_arm = _arc_arm_conv

# ==== 真摩擦抓取教师（REC_ARM_GRASP=1）========================================
# 把 probe_grasp_asset.py 已过判据的配方移植进录制链：感测（瞬移前顶面/壁面
# 射线）→ 关节插值到 Q_HOVER → 面心伺服悬停 → 下探（或穿线夹壁）→ 合爪A
# （腕滚转冻结 + 物体世界 xy 伺服）→ 静置 → 提升 → 搬运到目标 → 释放。
# 未列入计划或 physical=False 的资产回退 _arc_arm_conv 运动学焊接（需 REC_ARM_CONV=1）。
if os.environ.get("REC_ARM_GRASP"):
    import math as _math
    import numpy as _np
    import omni.physics.core as _pc
    from pxr import PhysicsSchemaTools as _PST

    if "_arc_arm_conv" not in globals():
        print("[grasp] 警告：未启用 REC_ARM_CONV，回退链不可用", flush=True)

    # 官方 2F-85（vendor/isaacsim_assets，Physx_parallel_grip）实测几何：
    # 垫面心 = left/right inner_finger 连杆原点（probe cmd0 两原点重合、
    # gap=0）；指尖最低角在**指尖自身 link 系**里是常向量（probe35，开/预/
    # 合三态实测不变 <2mm，L/R 镜像）——四杆转动时指尖刚体自转，必须用
    # fingertip link 位姿而非 inner_finger 原点+定常下垂（后者开合间
    # 假性升降 ~50mm，probe30/31 混判的直接教训）。最低角是前伸台阶尖
    # （tips 系 y≈±45mm、垂距 0.147），与垫面纵深共同构成夹持带。
    # 注意：probe63 射线量到的"fc−0.135"是相对两原点中点 fc 的世界系
    # 距离（fc 随 fj 漂移 6mm），与本 link 系常量不是同一坐标系，勿混改。
    _TIP_D = {"L": _np.array([0.0095, -0.0470, 0.1474]),
              "R": _np.array([0.0101, 0.0437, 0.1466])}
    # tip 并被并入 inner_finger 时的回退常量：probe37 实测 t_rel=0、R_rel=I
    # （tip link 原点与 inner_finger 同帧），故 c ≡ _TIP_D，开/预/合不变。
    _IF_C = _TIP_D
    # 垫板内侧面参考点（link 帧）：probe38 linkAABB —— L 内面 y=−43.5、
    # R 内面 y=+43.5，z 取垫板中段 0.13（面平行时投影距对 z 不敏感）。
    _PAD_FACE = {"L": _np.array([0.0, -0.0435, 0.130]),
                 "R": _np.array([0.0, 0.0435, 0.130])}
    # 瞬移位姿 12 维。后 6 位必须与官方夹爪的约束自洽分支一致（probe34b2
    # 驱动+16 迭代实测稳态：finger=q 时 rok/lif/rif/lifk/rifk = +q,−q,+q,
    # −q,−q）。沿用旧 4 杆 [+,+,−,−,+] 会在瞬移时把连杆扭到镜面分支再回弹。
    _Q_HOVER = [-1.102955, -1.239804, 1.756828, -1.666438, -1.73163,
                3.141746, 0.819988, -0.819985, 0.820196, -0.820148,
                -0.820037, -0.820162]
    # 官方 2F-85 真实**垫面开口** ↔ finger_joint（probe39b：物理 link 位姿
    # + 垫板 link 帧常量实测；BBoxCache 只反映 USD 静止位，不可用于动测量）。
    # 关键修正：垫板内侧面偏出杆原点 ±43.5mm（probe38），fj=0 垫面开口
    # 87mm=全开；**fj 增大才闭合**，0.82≈全闭（0.6mm）。旧表把"原点间
    # 收敛量"当开口且方向相反——smoke7 的 close 0.3048→0.0659 实为把开口
    # 从 58.5 张到 81.2mm，垫面全程没碰到 Ø10.6 的管（fj_block=cmd、
    # dz=0 的直接原因）。
    _GAP_TAB = [(0.00, 87.0), (0.15, 73.5), (0.30, 58.5), (0.45, 42.4),
                (0.60, 25.7), (0.75, 8.6), (0.82, 0.6)]
    # 旧 4 杆夹爪的标定表：仅用于把计划里 pre/close 的旧关节值换算到官方
    # 夹爪（等效物理开口不变），运行期几何一律走 _GAP_TAB。
    _GAP_TAB_OLD = [(0.18, 6.29), (0.20, 8.26), (0.22, 10.25), (0.24, 12.26),
                    (0.28, 16.34), (0.34, 22.60), (0.40, 29.00), (0.48, 37.73),
                    (0.54, 44.38), (0.60, 51.10), (0.70, 62.37), (0.80, 73.65)]

    def _fj_for_gap(gap_m):
        _gs = [g for _, g in _GAP_TAB]
        _fs = [f for f, _ in _GAP_TAB]
        return float(_np.interp(gap_m * 1e3, _gs[::-1], _fs[::-1]))

    def _conv_plan_fj(v_old):
        """旧夹爪关节值 → 物理开口 → 官方夹爪关节值。"""
        _fs = [f for f, _ in _GAP_TAB_OLD]
        _gs = [g for _, g in _GAP_TAB_OLD]
        if v_old < _fs[0]:
            _gap = _gs[0] - (_fs[0] - v_old) * (_gs[1] - _gs[0]) / (_fs[1] - _fs[0])
        else:
            _gap = float(_np.interp(v_old, _fs, _gs))
        return _fj_for_gap(_gap * 1e-3)

    _CLEAR = 0.06

    # 物理抓取计划（各数值来自 probe_grasp_asset.py 判据通过的实测）
    _GRASP_PLANS = {
        "/World/TaskArea/Objects/CentrifugeTubes/RackPool/Tube_R03_C11":
            dict(pre=0.40, close=0.175, grasp_bot_z=0.8800, thread=False),
        "/World/TaskArea/Stations/Cryovial_3":
            dict(pre=0.40, close=0.175, grasp_bot_z=0.8800, thread=False),
        "/World/TaskArea/Objects/Tubes/RackPoolLarge/Tube_A03/TubeWithCap/Tube/Tube":
            # 真摩擦横跨：u→+y 放宽轴（probe51：格壁 −x 30mm / +x 66 / ±y 102）。
            # probe56 活体校准：官方 2F-85 指面会聚集中在行程末段——cmd 0.79
            # 对 Ø28 真壁（BodyCollision_Main Ø28 z[0.900,0.978]）仍零接触，
            # 深程 0.80–0.82 才夹到。close_gap 0.0029 经旧表反查 ≈ cmd 0.808
            # （表在 straddle 中段失真，仅作 fj 换算器用）。
            # 2026-12-04 六档扫描定版：cmd 是混沌敏感区——0.817 反而
            # 毁掉夹持（lift 34mm / carry 滑 0.33），0.800 才是全链稳定档
            # （v4：lift +74.7mm、carry slip 0.0030）。v6 = v4 精确复现 +
            # place_step 1.0mm + 放置收敛后静置 20 拍再释放，专治 place
            # 下降段脱手（v4 唯一失败点：管坠桌滚 192mm）。
            # cad11x 同参复跑翻车（lift +43.4 / carry 滑 0.514）；cad11y/z
            # 光壁垫带 0.919–0.955 两版全灭（首触轻搭无摩擦，微抬把管棘
            # 轮上推到指背）→ 垫带回 v4 唇口带 0.9417–0.978（v4 lift
            # +74.7 / slip 0.0030 的原始成功带），合爪改压紧式自适应：
            # 过首触继续收拢到 fj 滞后 ≥0.10（实压）再停，微抬 3mm 验握。
            # 2026-12-04 探针定案：管碰撞体=BodyCollision_Main 圆柱
            # z[0.9003,0.9779] + Tip 胶囊 + Thread z[0.9875,0.9973] +
            # ClosedStop 唇环 z0.9965。cad12c/d 实锤 −0.016（垫底 0.9808）
            # 落在幽灵带：垫面全在实心管身（顶 0.9778）上方，全合 lag
            # 0.002–0.02、touchmove 2.6mm 轻触、GRIPCHK dz≈0 三次诚实
            # FAIL。垫带回 v4 实心带 −0.055（垫底 0.9418，垫面覆盖
            # 0.9418–0.9798≈整个实心带、架环顶 0.9319 上留 10mm），
            # PADZ_CORR 已保证垫底=射线真值，不再受 FK±12mm 谎言影响。
            # cad12g：PADZ_CORR 把垫底锚到射线真值 0.9418（比 v6 的 FK
            # 布置低 ~3mm）→ v6 原本搭上颈肩的楔角丢失、carry 滑 0.0601。
            # cad12m 定案：cad12j 探针+离线 USD 实锤——RB 原点在管底
            # (z0.8823)，管在架内绕底可倾；合爪 cmd 0.800 = 垫隙 2.9mm，
            # 对 Ø29.1 真壁（visual_101 也带 CollisionAPI）过行程 24mm，
            # 合爪段就是碾管过程：垫板把管顶挤离 6mm（67.7mm×tan5.5°）、
            # 合到彼此互碰 fj 0.7990、单侧楔挂 carry 滑 0.05–0.51。
            # 修法：①合爪只压到实测宽−2.6mm（垫隙 26.5mm→cmd≈0.59），
            # 到面即停，10N 压持不碾压；②顶截面双轴定心 TCEN 平移 gxy。
            # latcen=False（LATCEN 20mm 起点落在管壁外/命中 TubeRack 假壁），
            # tilt_aim=False（四元数倾角 1.56° 被合爪后实测 5.5° 否定）。
            dict(straddle=True, yaw_to=90, grasp_from_top=-0.055,
                 adapt=False, padz_corr=False, latcen=False,
                 tilt_aim=False, topcen=True,
                 close_gap=0.0265, lift=0.075, carry_step=0.0025,
                 place_step=0.0010),
        "/World/TaskArea/Stations/Dish100":
            # 皿 Ø89 > 钳口 84.1：夹持几何不可能（pinch 实测壁厚 17.4mm 是
            # 盖沿，yaw 后 hover 伺服发散 139 拍未收敛、拖盘 72mm）。改推挡：
            # 闭合垫推底面圆环到目标。probe50：低推带(zb≈0.878) 可碰壁半径
            # 实测 ≈38.3mm（皿身 Ø76.6），非盖沿 44.5——旧 R=44.5 把 fc 停在
            # 真壁外 4.2mm → PUSH_NO_TOUCH 构造性零接触。垫前沿≈fc（Pu 到
            # D=38.26 仍无接触、R−2 复现皿不动），故 R 改 0.0383。
            dict(push=True, shape="circle", radius=0.0383, push_z=0.004),
        "/World/TaskArea/Stations/WellPlate96":
            # 板 120×80 > 钳口 84.1，同上改推挡；短边 80 沿 y 时支撑半径
            # = hx|dx|+hy|dy|（hx=60 长半/x，hy=40 短半/y）。
            dict(push=True, shape="box", hx=0.060, hy=0.040, push_z=0.004),
        "/World/TaskArea/CultureMedia/Reservoir":
            # 抓取历代失败：40mm 短轴横跨垫面在槽壁内侧空合（cad11z fj
            # 0.643 滞后 0.001 直落、carry/lift 全零），唇口/薄壁坡无楔持。
            # 判定谓词只看件是否到目标位 → 改物理推挡（同 dish/wellplate）。
            # 60×40×23 盒，hx=30/hy=20；d≈+x 沿长边推 30mm 半宽面。
            # push_frac=0.2：默认 40% 带=贴顶棱（z≈bot+9.2mm 对 23mm
            # 高船），cad12a 三轮首触 launch 跳 6–15mm、末程爬垫翻船
            # （dz +47mm）；压到 4.6mm 贴底推，力线过质心。
            dict(push=True, shape="box", hx=0.030, hy=0.020, push_z=0.004,
                 push_frac=0.2),
        # WellPlate96：板宽 80/120mm 略超钳口最大开口 84.1mm 的安全侧隙，抓不了 →
        # 不进抓取链（见 rec_asset_showcase：该资产录制纯接近演示，无假抓取）。
        # 枪头 200µL：躺倒轴向对夹（2026-12-04 第五次定版）。站姿颈口顶
        # 向下两次实测否决：垫面在 z 可达带内合爪，0.25g 枪头随闭合楔速
        # 下沉 −4.2/−13mm，环顶滑出垫带后合于空气。躺倒径向捏两次亦否决：
        # 垫面 0.8757/0.8748 两档 closeA 中枪头仍向 +y 滚逃 5.1/5.6mm，
        # lift 零握持。轴向对夹（yaw_to=0 令 u→x，闭向沿枪头轴）：平面+
        # 锥尖两点接触、无滚动自由度。第三测 cad11i：q5 大角度旋转带出
        # 垫面俯仰（58.5mm 开口 zL/zR=0.8741/0.8764，锥尖侧垫底 0.8764 >
        # 轴高 0.8757 → 面从锥尖上方掠过碾上锥面坡，把枪头挤出 16.5mm
        # 后搁垫顶随臂抬、carry 滑落 733mm）。第四测 cad11j：第二遍关节
        # 调平沿零空间漂移 370mm，hover2 到上限仍差 118mm，合爪于空气。
        # 本次修：relevel_after_yaw=True 在姿态锁处把 dR=R*·Rlᵀ 前乘进
        # hold_quat（不动关节，下降段 6-DOF 伺服顺带转平垫面）。
        # grasp_bot_z 0.8745；pre 0.666→开口 58.5mm；close 0.157→cmd 0.790
        # →目标 gap 4.0mm，对 Ø5.8 颈环 0.9mm/侧过盈。证据链：cad11s 轴向
        # 对夹锥面真实接触后沿锥尖楔挤 +17mm（lift dz +0.0001）否决；cad11t
        # u 卡 24.3° 扭不动（q5 滚 0.95rad 仅动 2°）→ 件轴转 −65.7° 令管轴
        # ⊥ u（wrapper Rz）；cad11u/v 径向几何全对但 fj 两档均精确达 cmd 零
        # 挡停——占用图定论：垫面平面带只到 z≥0.881（指体底被桌面钉在
        # 0.8747），躺地颈环顶 0.8795 差 1.5mm 永远捏空。cad11w：颈环搁在
        # 8.3mm 静态导轨（CollarRest，顶 0.8800），颈环带 [0.8800,0.8858]
        # 与垫面重叠 4.8mm；导轨 5mm 宽落在两指下段倒角（±3-4mm）空档内。
        # 垫带 z 上限 0.905，压入后垫+导轨三点固定，lift 脱离导轨。
        # 躺放无需 lay_down：carry 已横置，place_z=0.8766 即躺放轴高，
        # 落面后原点 z 与判据 z_expect 0.8761 相容（z_tol 0.02）。
        "/World/TaskArea/Objects/Tips/RackPool/Tip_B04":
            dict(pre=0.666, close=0.157, grasp_bot_z=0.8745, yaw_to=0,
                 grasp_xy_off=(0.0026, -0.0058), lift=0.045, carry_step=0.0025,
                 close_frames=60, place_z=0.8766, place_step=0.0015,
                 relevel_after_yaw=True, place_xy=(-1.55, -1.3)),
    }

    # 计划里的 pre/close 是旧 4 杆夹爪关节空间标定的数；按等效开口换算到
    # 官方 2F-85 关节空间（straddle/push 计划不含这两个键，走 _fj_for_gap）。
    for _pp in _GRASP_PLANS.values():
        for _kk in ("pre", "close"):
            if _kk in _pp:
                _pp[_kk] = _conv_plan_fj(_pp[_kk])

    _Q = [_pc.get_physics_scene_query_interface()]

    def _ray(o, d, maxd=1.0):
        _ret, _hit = _Q[0].raycast_closest(
            (float(o[0]), float(o[1]), float(o[2])),
            (float(d[0]), float(d[1]), float(d[2])), maxd, True)
        if not _ret:
            return None, None
        try:
            _path = _PST.intToSdfPath(_hit.rigid_body).pathString
        except Exception:
            _path = "?"
        _p = _hit.position
        return _path, _np.array([float(_p[0]), float(_p[1]), float(_p[2])])

    def _quat_R(q):
        x, y, z, w = q
        return _np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    class _GraspCtx(object):
        """与 probe_grasp_asset.py 同一套 pad 几何/伺服数学，tick 走录制器。"""

        def __init__(s, mover, arm):
            s.mv = mover
            s.arm = arm
            s.art = arm.art
            s.physx = mover.physx
            def _li(nm, opt=False):
                try:
                    return s.art.get_link_index(nm)
                except KeyError:
                    bn = list(s.art.body_names or [])
                    hit = [i for i, n in enumerate(bn) if n == nm or n.endswith(nm)]
                    if hit:
                        return hit[0]
                    if opt:
                        return None
                    print("[grasp] !! link 表(%d)=%s 里找不到 %s"
                          % (len(bn), bn, nm), flush=True)
                    raise
            print("[grasp] art link 表(%d)=%s" % (
                len(s.art.body_names or []), list(s.art.body_names or [])),
                flush=True)
            s.iL = _li("left_inner_finger")
            s.iR = _li("right_inner_finger")
            # fingertip 子 link 可能被 fixed-joint 并链（16 链解析缓存，见上
            # ArmFollower 延迟实例化处）：缺了就走 inner_finger 帧常量回退。
            s.iTL = _li("left_fingertip", opt=True)
            s.iTR = _li("right_fingertip", opt=True)
            s.roll = [None]
            s.hold_quat = None

        def tick(s):
            s.mv.tick()

        def obj_pose(s, path):
            r = s.physx.pose(path)
            if not r:
                return None
            return _np.asarray([float(v) for v in r[0][:3]], dtype=_np.float64)

        def obj_axis_xy(s, path, z_ref):
            # 刚体主轴（局部 +z）在 z_ref 高度的 xy 轴心。as_quat 给
            # (w,x,y,z)，_quat_R 吃 (x,y,z,w)。倾角 >20°（a2<0.94）
            # 视为非立管，返回 None 让调用方回退根 xy。
            r = s.physx.pose(path)
            if not r or r[1] is None:
                return None
            p, q = r
            R = _quat_R((q[1], q[2], q[3], q[0]))
            a = R @ _np.array([0.0, 0.0, 1.0])
            if float(a[2]) < 0.94:
                return None
            sl = a[:2] / float(a[2])
            xy = (_np.asarray([float(p[0]), float(p[1])], dtype=_np.float64)
                  + sl * (float(z_ref) - float(p[2])))
            return xy, float(_np.hypot(sl[0], sl[1]))

        def topcen(s, zq):
            # 开爪态四向壁线测管顶截面圆心（fc 系 u/w 偏移，单位 mm）。
            # 射线从爪腔内 fc±18mm 出发（避开指体 |u|≥30、不出爪腔），
            # 两高度各一组；命中按中点取圆心——中点与轴向符号约定无关。
            # 只认 TubeWithCap（"TubeRack"/SlotAnchors 不含此串，排除假壁）。
            out = []
            for _zq in (zq, zq + 0.012):
                fcc, _gp, uu, ww = s.face_geom()
                walls = {}
                for _axn, _ax in (('u', uu), ('w', ww)):
                    for _sg in (-1.0, 1.0):
                        _ox = (float(fcc[0]) + float(_ax[0]) * _sg * 0.018)
                        _oy = (float(fcc[1]) + float(_ax[1]) * _sg * 0.018)
                        _pp, _hh = _ray((_ox, _oy, _zq),
                                        (-float(_ax[0]) * _sg,
                                         -float(_ax[1]) * _sg, 0.0), 0.055)
                        if _hh is None or not _pp:
                            continue
                        if "TubeWithCap" not in _pp:
                            continue
                        _d = (((float(_hh[0]) - float(fcc[0]))
                               * float(_ax[0]))
                              + ((float(_hh[1]) - float(fcc[1]))
                                 * float(_ax[1]))) * 1e3
                        # 起点在碰撞体内时 PhysX 返回距离 0（d≈±18 整）——
                        # 该读数无效，跳过。
                        if abs(abs(_d) - 18.0) < 0.05:
                            continue
                        walls[(_axn, _sg)] = _d
                _uc = _wc = None
                if ('u', -1.0) in walls and ('u', 1.0) in walls:
                    _uc = 0.5 * (walls[('u', -1.0)] + walls[('u', 1.0)])
                if ('w', -1.0) in walls and ('w', 1.0) in walls:
                    _wc = 0.5 * (walls[('w', -1.0)] + walls[('w', 1.0)])
                out.append((_uc, _wc))
            return out

        def link_pose(s, i):
            T = _np.asarray(s.arm.view.get_link_transforms(), dtype=_np.float64)[0]
            row = T[i]
            return row[:3].copy(), _quat_R(row[3:7])

        def pad_bottom_z(s, side):
            iT = s.iTL if side == "L" else s.iTR
            if iT is not None:
                p, R = s.link_pose(iT)
                return float(p[2] + (R @ _TIP_D[side])[2])
            # 并链回退：tip 焊死在 inner_finger 上，c = t_rel + R_rel @ δ 是
            # 刚体常量（probe37 标定，开/预/合不变）。
            p, R = s.link_pose(s.iL if side == "L" else s.iR)
            return float(p[2] + (R @ _IF_C[side])[2])

        def face_geom(s):
            # 官方夹爪垫板内侧面参考点（link 帧）：probe38 linkAABB —— L 内面
            # y=−43.5、R 内面 y=+43.5，垫板中段 z=0.13；面间距 = 两内面点沿
            # 闭合轴的投影距。facfc 修正（cad11q）：面心必须取**两内面点
            # 中点**，不能取杆原点中点——腕部滚转后两指偏移同向不互消，躺倒
            # tip200 实测原点中点 fc 距真实垫面 110mm（colmap 世界列 y
            # −1.386 vs fc y −1.4985），伺服把垫送去合空气的直接根源。
            pL, RL = s.link_pose(s.iL)
            pR, RR = s.link_pose(s.iR)
            d = pR - pL
            u = d.copy()
            u[2] = 0.0
            nu = float(_np.linalg.norm(u))
            if nu < 5e-4:
                # fj=0 全开时原点重合：退到左指连杆局部 −y（闭合轴）
                u = RL @ _np.array([0.0, -1.0, 0.0])
                u[2] = 0.0
                nu = max(float(_np.linalg.norm(u)), 1e-9)
            u = u / nu
            w = _np.cross(_np.array([0.0, 0.0, 1.0]), u)
            fL = pL + RL @ _PAD_FACE["L"]
            fR = pR + RR @ _PAD_FACE["R"]
            fc = 0.5 * (fL + fR)
            gap = abs(float((fL - fR) @ u))
            return fc, gap, u, w

        def stepc(s, wt_t, grip):
            if s.hold_quat is not None:
                return s.arm.step(wt_t, grip, target_quat=s.hold_quat,
                                  rot_w=2.0)
            q, qd, p, quat = s.arm.state()
            err = _np.asarray(wt_t, dtype=_np.float64) - p[:3]
            J = _np.asarray(s.art.get_jacobians(), dtype=_np.float64)
            Jw = J[0, s.arm.jac_idx, :3, :6]
            A = Jw @ Jw.T + (s.arm.damping ** 2) * _np.eye(3)
            dq = Jw.T @ _np.linalg.solve(A, err)
            n = float(_np.linalg.norm(dq))
            if n > s.arm.max_step:
                dq *= s.arm.max_step / n
            qt = q.copy()
            qt[:6] = q[:6] + dq
            if s.roll[0] is not None:
                qt[5] = s.roll[0]
            qt[6] = max(0.0, min(s.arm.grip_max, float(grip)))
            if s.art.num_dof >= 12:
                g = qt[6]
                qt[7], qt[8] = g, -g
                qt[9], qt[10], qt[11] = g, -g, -g
            s.art.set_joint_position_targets(qt.reshape(1, -1))
            return qt

    def _arc_arm_grasp(self, path, xyz, frames, lift, arm, hover, approach=12):
        name = path.rsplit("/", 1)[-1]
        P = _GRASP_PLANS.get(path)
        if P is None or P.get("physical") is False:
            print("[grasp] %-20s 无物理计划，回退运动学焊接" % name, flush=True)
            return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
        G = _GraspCtx(self, arm)
        tick = G.tick
        op0 = G.obj_pose(path)
        if op0 is None:
            print("[grasp] %-20s 物体读不到位姿，回退运动学" % name, flush=True)
            return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
        print("[grasp] START %-20s op0=%s goal=%s" % (
            name, _np.round(op0, 4), _np.round(xyz, 4)), flush=True)

        # 推挡模式：宽件（皿 Ø89 / 板 80×120）超钳口 84.1mm 安全侧隙，夹不了；
        # 闭合垫当推板从对侧推到目标 xy。不走上方的抓取链。
        if P.get("push"):
            return _push_flow(self, G, path, xyz, op0, P, tick)

        # 感测（瞬移前）：顶面射线（开口件打到的就是腔底）
        hp, hit_top = _ray((op0[0], op0[1], 1.60), (0, 0, -1), 1.0)
        top_z = hit_top[2] if hit_top is not None else float("nan")
        if hp and hp.startswith("/World/Robot"):
            top_z = float("nan")
        if P.get("grasp_bot_z") is not None:
            grasp_bot = P["grasp_bot_z"]
        elif _np.isfinite(top_z):
            grasp_bot = top_z + P.get("grasp_from_top", 0.004)
        else:
            grasp_bot = op0[2] + 0.010
        hover_bot = (top_z + _CLEAR) if _np.isfinite(top_z) else grasp_bot + 0.08
        print("[grasp] TOPR %s z=%.4f grasp_bot=%.4f hover_bot=%.4f" % (
            hp, top_z, grasp_bot, hover_bot), flush=True)

        # pinch 径向感测（瞬移前：瞬移后腕部悬在物体上方会挡住顶面射线）
        if P.get("pinch"):
            wall_top, wp_top = -1e9, None
            for go in (P["guess_off"], P["guess_off"] + 0.001,
                       P["guess_off"] + 0.002, P["guess_off"] - 0.001,
                       P["guess_off"] + 0.003):
                wp_, wh = _ray((op0[0] + go, op0[1], 1.60), (0, 0, -1), 1.0)
                if wh is None or (wp_ or "").startswith("/World/Robot"):
                    continue
                if float(wh[2]) > wall_top:
                    wall_top, wp_top = float(wh[2]), wp_
            if wp_top is None or wall_top < op0[2] + 0.004:
                print("[grasp] FATAL pinch 壁顶扫描失败 top=%.4f@%s，回退运动学" % (
                    wall_top, wp_top), flush=True)
                return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
            zs = wall_top - 0.009
            ip_, ih = _ray((op0[0], op0[1], zs), (1, 0, 0), 0.35)
            op_, oh = _ray((op0[0] + 0.15, op0[1], zs), (-1, 0, 0), 0.35)
            if (ih is None or (ip_ or "").startswith("/World/Robot")
                    or oh is None or (op_ or "").startswith("/World/Robot")):
                print("[grasp] FATAL pinch 内外端缺失 in=%s out=%s，回退运动学" % (
                    ip_, op_), flush=True)
                return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
            in_r = float(ih[0] - op0[0])
            out_r = float(oh[0] - op0[0])
            thick = out_r - in_r
            if not (0.0008 <= thick <= 0.030):
                print("[grasp] FATAL pinch 跨距异常 %.4f，回退运动学" % thick,
                      flush=True)
                return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
            gxy = op0[:2] + _np.array([0.5 * (in_r + out_r), 0.0])
            thread_fj = _fj_for_gap(max(thick + 0.003, 0.003))
            close_fj = _fj_for_gap(max(thick - 0.0006, 0.0008))
            top_z = wall_top
            grasp_bot = wall_top - 0.014
            hover_bot = wall_top + _CLEAR
            print("[grasp] PINCH in=%.4f out=%.4f thick=%.4f top=%.4f gxy=%s "
                  "thread_fj=%.3f close_fj=%.3f" % (
                      in_r, out_r, thick, wall_top, _np.round(gxy, 4),
                      thread_fj, close_fj), flush=True)

        # 瞬移 Q_HOVER：必须瞬时写位（探针同款）。48 帧关节插值从 reset 位姿
        # 到 Q_HOVER 的关节直线路径会扫过管架顶——实测把 1.5mL 管撞飞 33mm
        # （hover2 obj 已位移），合爪空咬后物体伺服把腕带飞。瞬时写无扫掠。
        qh = _np.array(_Q_HOVER, dtype=_np.float64)
        G.art.set_joint_positions(qh.reshape(1, -1))
        G.art.set_joint_position_targets(qh.reshape(1, -1))
        _dbg = bool(os.environ.get("REC_DBG_GRASP"))
        for _ in range(20):
            tick()
        q, qd, wp, wq = G.arm.state()
        wt = wp.copy()
        print("[grasp] STAGE hover wrist=%s q5=%.4f" % (
            _np.round(wt, 5), q[5]), flush=True)
        if _dbg:
            _g0 = G.face_geom()
            print("[dbg-grasp] post-teleport q6..=%s gap=%.4f fc=%s q0..5=%s" % (
                _np.round(q[6:], 4), _g0[1], _np.round(_g0[0], 4),
                _np.round(q[:6], 4)), flush=True)

        # 垫面调平：Q_HOVER 腕角表是按旧 temp 爪安装系标定的；官方 2F-85
        # 焊接系不同（kit 日志 robot_gripper_joint disjoint 警告），沿用会让
        # 整手带俯仰下探——垫面斜着合拢、管从未被罩住（smoke9 up-grid 实测
        # 垫底斜面 z 1.08→0.885 跨 110mm，垫全部在管的一侧）。用左 tip link
        # 旋转雅可比把垫面伺服回装配竖直位（R*=diag(1,-1,-1)：垫底朝下、
        # 走廊沿世界 y），随后 hold_quat 捕获的就是调平后的腕部姿态。
        # 计划键 relevel_after_yaw：q5 大角度旋转会带出垫面俯仰残差，
        # 姿态锁处把矫正旋转前乘进 hold_quat（见该处注释）。
        _Rstar = _np.array([[1.0, 0.0, 0.0],
                            [0.0, -1.0, 0.0],
                            [0.0, 0.0, -1.0]])
        _iT = G.iTL if G.iTL is not None else G.iL

        def _tilt(Rl):
            _d = Rl @ _np.array([0.0, 0.0, 1.0])
            return _math.degrees(_math.acos(max(-1.0, min(
                1.0, float(-_d[2])))))

        def _do_level():
            _t0 = _tilt(G.link_pose(_iT)[1])
            _it = 0
            for _it in range(160):
                _, _Rl = G.link_pose(_iT)
                _e = 0.5 * (_np.cross(_Rl[:, 0], _Rstar[:, 0])
                            + _np.cross(_Rl[:, 1], _Rstar[:, 1])
                            + _np.cross(_Rl[:, 2], _Rstar[:, 2]))
                if float(_np.linalg.norm(_e)) < 0.02:
                    break
                _Jm = _np.asarray(G.art.get_jacobians(), dtype=_np.float64)
                _Jr = _Jm[0, G.arm.jac_idx, 3:6, :6]
                _A = _Jr @ _Jr.T + (0.05 ** 2) * _np.eye(3)
                _dq = _Jr.T @ _np.linalg.solve(_A, _e)
                _dn = float(_np.linalg.norm(_dq))
                if _dn > 0.15:
                    _dq *= 0.15 / _dn
                _q, _, _, _ = G.arm.state()
                _qt = _q.copy()
                _qt[:6] = _q[:6] + _dq
                G.art.set_joint_position_targets(_qt.reshape(1, -1))
                tick()
            for _ in range(20):
                tick()
            return _t0, _tilt(G.link_pose(_iT)[1]), _it

        if os.environ.get("GRASP_NO_LEVEL") != "1":
            _t0, _t1, _it = _do_level()
            q, qd, wp, wq = G.arm.state()
            wt = wp.copy()
            print("[grasp] LEVEL tilt %.1f° -> %.1f° iters=%d fc=%s" % (
                _t0, _t1, _it, _np.round(G.face_geom()[0], 4)),
                flush=True)

        # 壁面感测：pinch=径向对准捏（皿：+x 径向壁）；yaw_to=横跨轴对齐
        # （槽：u→+y 短轴 40mm）。都在此标定 u 角，pinch 射线方向随之吻合。
        if P.get("pinch") or P.get("yaw_to") is not None:
            tgt = 0.0 if P.get("pinch") else _math.radians(float(P["yaw_to"]))

            def _u_ang():
                return _math.atan2(float(G.face_geom()[2][1]),
                                   float(G.face_geom()[2][0]))
            # 基准改用当前（调平后）关节：Q_HOVER 表是旧 temp 爪安装系的，
            # 从这里回退会把垫面调平撤销。
            q0 = G.arm.state()[0].copy()
            a0 = _u_ang()
            qc = q0.copy()
            qc[5] += 0.10
            G.art.set_joint_position_targets(qc.reshape(1, -1))
            for _ in range(25):
                tick()
            a1 = _u_ang()
            k = (a1 - a0) / 0.10 if abs(a1 - a0) > 1e-3 else 1.0
            qc = q0.copy()
            err = _math.atan2(_math.sin(tgt - a1), _math.cos(tgt - a1))
            step = err / k
            it = 0
            while abs(step) > 0.02 and abs(qc[5] - q0[5]) < 1.0 and it < 6:
                qc[5] += step
                G.art.set_joint_position_targets(qc.reshape(1, -1))
                for _ in range(20):
                    tick()
                a1 = _u_ang()
                err = _math.atan2(_math.sin(tgt - a1), _math.cos(tgt - a1))
                step = err / k
                it += 1
            q, qd, wp, wq = G.arm.state()
            wt = wp.copy()
            print("[grasp] YAWCAL u=%.1f° tgt=%.1f° q5=%.4f it=%d k=%.2f" % (
                _math.degrees(a1), _math.degrees(tgt), qc[5], it, k), flush=True)

        # 姿态锁：纯位置伺服下腕部姿态走零空间，长距离下探会确定性甩腕
        # （v7 tube1p5/cryovial 同轨迹横漂 30mm、垫子在空中合拢）。标定完成
        # 即锁 quat，此后 stepc 全程 6-DOF（位置+姿态联合 DLS）。
        q, qd, _wp2, _wq2 = G.arm.state()
        G.hold_quat = _wq2.copy()
        if (P.get("relevel_after_yaw")
                and os.environ.get("GRASP_NO_LEVEL") != "1"):
            # yaw 标定后垫面残留俯仰（tip200 轴向：58.5mm 开口上 zL/zR
            # 差 2.3mm → 锥尖侧垫越过轴高、从锥面坡把件碾挤出钳口）。
            # 第二遍关节调平实测否决：160 拍零空间漂移把腕带偏 370mm，
            # 后续 hover2 到迭代上限仍差 118mm。改为不动关节——把 world
            # 系矫正旋转 dR=R*·Rlᵀ 前乘进 hold_quat，下降段 6-DOF 伺服
            # 顺带把垫面转回水平。
            def _R_quat(R):
                _tr = float(R[0, 0] + R[1, 1] + R[2, 2])
                if _tr > 0.0:
                    _s = _math.sqrt(_tr + 1.0) * 2.0
                    return _np.array([(R[2, 1] - R[1, 2]) / _s,
                                      (R[0, 2] - R[2, 0]) / _s,
                                      (R[1, 0] - R[0, 1]) / _s, 0.25 * _s])
                if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                    _s = _math.sqrt(
                        1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
                    return _np.array([0.25 * _s, (R[0, 1] + R[1, 0]) / _s,
                                      (R[0, 2] + R[2, 0]) / _s,
                                      (R[2, 1] - R[1, 2]) / _s])
                if R[1, 1] > R[2, 2]:
                    _s = _math.sqrt(
                        1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
                    return _np.array([(R[0, 1] + R[1, 0]) / _s, 0.25 * _s,
                                      (R[1, 2] + R[2, 1]) / _s,
                                      (R[0, 2] - R[2, 0]) / _s])
                _s = _math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
                return _np.array([(R[0, 2] + R[2, 0]) / _s,
                                  (R[1, 2] + R[2, 1]) / _s, 0.25 * _s,
                                  (R[1, 0] - R[0, 1]) / _s])
            _, _Rl = G.link_pose(_iT)
            _x1, _y1, _z1, _w1 = _R_quat(_Rstar @ _Rl.T)
            _x2, _y2, _z2, _w2 = _wq2
            G.hold_quat = _np.array([
                _w1 * _x2 + _w2 * _x1 + _y1 * _z2 - _z1 * _y2,
                _w1 * _y2 + _w2 * _y1 + _z1 * _x2 - _x1 * _z2,
                _w1 * _z2 + _w2 * _z1 + _x1 * _y2 - _y1 * _x2,
                _w1 * _w2 - _x1 * _x2 - _y1 * _y2 - _z1 * _z2])
            print("[grasp] QUATFIX tilt=%.1f° hold_quat 前乘 dR" % (
                _tilt(_Rl),), flush=True)

        # 壁面标定后独立派发：yaw_to 只做 u 轴预标定，不得吞掉后续分支
        # （旧 elif 链使 straddle+yaw_to 的计划跳过 gxy 赋值 → UnboundLocalError）
        if P.get("thread"):
            fc0, gap0, u0, w0 = G.face_geom()
            zg = op0[2] + 0.004
            scan = {}
            for sgn in (1.0, -1.0):
                o = op0 + u0 * (0.22 * sgn)
                pp, ph = _ray((o[0], o[1], zg),
                              (-u0[0] * sgn, -u0[1] * sgn, 0.0), 0.30)
                scan[int(sgn)] = None if ph is None else (
                    0.22 - float(_np.linalg.norm(ph - op0)), pp)
                print("[grasp] SCAN u%+d hit=%s d=%s" % (
                    int(sgn), pp, "None" if scan[int(sgn)] is None
                    else "%.4f" % scan[int(sgn)][0]), flush=True)
            side = None
            for sgn in (1, -1):
                v = scan[sgn]
                if v is not None and not (v[1] or "").startswith("/World/Robot"):
                    side = sgn
                    break
            if side is None:
                print("[grasp] FATAL 穿线扫描无有效壁面，回退运动学", flush=True)
                return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
            rad_r = 0.22 - scan[side][0]
            gxy = op0[:2] + u0[:2] * side * (rad_r - 0.001)
            ip, ih = _ray((op0[0], op0[1], zg + 0.008),
                          (u0[0] * side, u0[1] * side, 0.0), 0.30)
            if ih is None or (ip or "").startswith("/World/Robot"):
                print("[grasp] FATAL 内壁量厚失败，回退运动学", flush=True)
                return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
            in_r = float(_np.linalg.norm(ih - op0))
            thick = rad_r - in_r
            thread_fj = _fj_for_gap(max(thick + 0.002, 0.003))
            close_fj = _fj_for_gap(max(thick - 0.0006, 0.0008))
            print("[grasp] WALL side=%+d rad=%.4f thick=%.4f -> "
                  "thread_fj=%.3f close_fj=%.3f" % (
                      side, rad_r, thick, thread_fj, close_fj), flush=True)
        elif P.get("straddle"):
            # 横跨合拢：钳口沿 u 跨过物体（宽度实测 ≤74mm 才可行），
            # 下降时开度=宽+10mm 不碰壁，合爪到 宽−0.6mm 双侧摩擦
            if "_extent_along" not in globals():
                print("[grasp] FATAL 无 _extent_along（需 REC_ARM_CONV=1），"
                      "回退焊接", flush=True)
                return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
            u_s = G.face_geom()[2]
            width_u = _extent_along(self.stage, path, u_s)
            # 门限 71mm：钳口开 84.1mm 时侧隙需 ≥6mm/侧，否则下降必蹭壁
            # （第十轮 Reservoir 73.3mm 对角宽仅余 0.17mm/侧 → 被推出 0.85m）
            if width_u is None or not (0.008 <= width_u <= 0.071):
                print("[grasp] FATAL straddle 宽度 %s 不可跨（门限 71mm），"
                      "回退焊接" % (width_u,), flush=True)
                return _arc_arm_conv(self, path, xyz, frames, lift, arm, hover)
            P = dict(P)
            # 侧隙 18mm（旧 10mm）：合爪下摆/腕部倾角会让垫在下降段侧移
            # ±10mm 量级，10mm 侧隙在 reservoir 实测蹭壁→4 杆曲柄过卷（fj
            # 0.2757 vs cmd 0.634）。放宽后再合爪收壁。
            P["pre"] = _fj_for_gap(width_u + 0.018)
            # close_gap 计划键：物体整体 AABB 被盖/裙边撑大时（如 50mL 管
            # Ø28.2 实测被量成 39.8），按真实握持径合爪，否则合到空气。
            close_gap = P.get("close_gap")
            close_fj = _fj_for_gap(max(
                close_gap if close_gap else (width_u - 0.0006), 0.001))
            gxy = op0[:2].copy()
            # frac 密扫到 0.50：沿口带是 bbox 沿内侧的一条窄带（壁厚 1–3mm
            # ≈ frac 0.02–0.05），v6 reservoir 实测 0.30–0.49 粗采样全落在
            # 开口内打腔底、rim 扫描空转。上限按 bbox 顶夹紧，防止邻件/管
            # 架壁被误当沿口（bbox 顶=合法沿口上界）。
            rim_z = float("nan")
            _bt = _bbox_top(self.stage, path)
            for frac in (0.30, 0.38, 0.44, 0.46, 0.48, 0.49, 0.50):
                for ss in (1.0, -1.0):
                    rp_, rh = _ray((float(op0[0] + u_s[0] * ss * frac
                                          * width_u),
                                    float(op0[1] + u_s[1] * ss * frac
                                          * width_u), 1.60), (0, 0, -1), 1.0)
                    if rh is None or (rp_ or "").startswith("/World/Robot"):
                        continue
                    rz = float(rh[2])
                    if _bt is not None and rz > float(_bt) + 0.002:
                        continue
                    if not _np.isfinite(rim_z) or rz > rim_z:
                        rim_z = rz
            if (_np.isfinite(rim_z) and _np.isfinite(top_z)
                    and rim_z > top_z + 0.003):
                grasp_bot = rim_z + P.get("grasp_from_top", -0.008)
                print("[grasp] RIM z=%.4f (top ray %.4f)" % (
                    rim_z, top_z), flush=True)
            elif _np.isfinite(top_z):
                grasp_bot = top_z + P.get("grasp_from_top", -0.008)
            else:
                grasp_bot = op0[2] + 0.015
            print("[grasp] STRADDLE width_u=%.4f pre=%.3f close=%.3f "
                  "grasp_bot=%.4f" % (width_u, P["pre"], close_fj, grasp_bot),
                  flush=True)
        # yaw_to 只做 u 轴预标定，不吞分支：pinch 在感测期已定 gxy；其余
        # （含 yaw_to-only 的躺倒枪头）一律进通用分支。
        elif not P.get("pinch"):
            gxy = op0[:2].copy() + _np.asarray(
                P.get("grasp_xy_off", (0.0, 0.0)), dtype=float)
            # 抓取列重采样：顶面射线必须打在抓取点列上。躺倒细件在 prim
            # 原点列可能是空气/台面（tip200 实测中心射线打台面 0.8730，
            # grasp_bot 0.8690 垫下到台面下，DESC_STALL 后被桌反力撬翻）。
            if (float(_np.linalg.norm(gxy - op0[:2])) > 0.004
                    and P.get("grasp_bot_z") is None):
                hp2, hit2 = _ray((float(gxy[0]), float(gxy[1]), 1.60),
                                 (0, 0, -1), 1.0)
                if (hit2 is not None
                        and not (hp2 or "").startswith("/World/Robot")
                        and float(hit2[2]) > op0[2] - 0.002):
                    top_z = float(hit2[2])
                    grasp_bot = top_z + P.get("grasp_from_top", 0.004)
                    hover_bot = top_z + _CLEAR
                    print("[grasp] TOPR@gxy %s z=%.4f grasp_bot=%.4f "
                          "hover_bot=%.4f" % (
                              hp2, top_z, grasp_bot, hover_bot), flush=True)
                else:
                    # 重采样也打空：退到原点相对高度（不依赖射线）
                    grasp_bot = op0[2] + P.get("grasp_from_top", 0.004)
                    print("[grasp] TOPR@gxy 未命中(%s)，用原点相对 "
                          "grasp_bot=%.4f" % (hp2, grasp_bot), flush=True)
            thread_fj = None
            if "close" in P:
                close_fj = P["close"]

        # 台面保护：计划里不该有垫底低于台垫顶(0.8737)的目标。射线/计划
        # 异常时（0.8690/0.8617）下探会把垫驱进桌板，桌反力把指部压塌
        # （fj 0.09 << cmd）并撬翻腕部（v6 reservoir/tip200 样本全废）。
        grasp_bot = max(float(grasp_bot), 0.8742)

        # 1) 面心伺服到 (gxy, pad底=hover_bot)，同时合到 pre_fj
        #    位置式伺服（wt=基准+有界修正）。旧的增量累加式在受阻时等于
        #    误差积分器：恒定偏差 N tick 后目标漂 N×clip（tube50 实测 68mm）
        # 开口下探止于 top+0.10、合到 pre 后 descend 再走余量（probe2：pre
        # 开口 29mm 越顶无接触）。2026-12-03 smoke 的"开口楔指"实为指尖
        # 犁到台垫顶面（padding 矫正后复算：旧 padz 0.9966 时真实指尖
        # 0.870≈台垫 0.8737，开/合爪都在同一高度起硌），改序+下限后仅作
        # 双保险。
        _coarse_bot = (top_z + 0.10) if _np.isfinite(top_z) else hover_bot
        wt_h = wt.copy()
        # 粗对准迭代：Q_HOVER 是固定种子位，不保证落在目标上方（tube50 面心
        # 离目标 100mm+）。40 拍笛卡尔直线一轮只收敛 ~90%，之后 ±4mm/拍的
        # 细伺服补不回大缺口（v6 批 tube50 剩 45mm 全程停滞）。每轮重读面心
        # 重算目标、最多 3 轮，残差 <5mm 提前停；高度取两者较高，高位平移
        # 不扫掠夹具。
        for _ca in range(5):
            # 沉降取样：上一轮 ramp 结束时臂还在追 wt，立即读 fc 会把"臂滞后
            # 于 wt"当成"fc 落后于目标"，下一轮反向修正 → 过冲自激（tube50
            # 实测：wt 被推到目标外 84mm，hover2 只剩 ±12mm 权限救不回，
            # 合爪在管侧 51mm 的空气中完成）。每轮测量前先静止泵 20 拍。
            for _ in range(20):
                G.stepc(wt, 0.82)
                tick()
            _f0, _, _, _ = G.face_geom()
            _z0 = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
            wt_goal = wt + _np.array([gxy[0] - _f0[0], gxy[1] - _f0[1],
                                      _coarse_bot - _z0])
            if (abs(wt_goal[0] - wt[0]) < 0.005
                    and abs(wt_goal[1] - wt[1]) < 0.005
                    and abs(wt_goal[2] - wt[2]) < 0.005):
                break
            st0 = wt.copy()
            p1 = st0.copy()
            p1[2] = max(st0[2], wt_goal[2])
            for k in range(1, 41):
                wt[:] = st0 + (p1 - st0) * (k / 40.0)
                G.stepc(wt, 0.82)
                tick()
                if _dbg and k % 10 == 0:
                    _qq, _, _pp, _ = G.arm.state()
                    _fg = G.face_geom()
                    print("[dbg-grasp] ca%d r1 k=%2d fq=%.3f gap=%.4f wz=%.4f "
                          "padz=%.4f fc=%s" % (
                              _ca, k, _qq[6], _fg[1], _pp[2],
                              min(G.pad_bottom_z("L"), G.pad_bottom_z("R")),
                              _np.round(_fg[0], 4)), flush=True)
            for k in range(1, 41):
                wt[:] = p1 + (wt_goal - p1) * (k / 40.0)
                G.stepc(wt, 0.82)
                tick()
                if _dbg and k % 10 == 0:
                    _qq, _, _pp, _ = G.arm.state()
                    _fg = G.face_geom()
                    print("[dbg-grasp] ca%d r2 k=%2d fq=%.3f gap=%.4f wz=%.4f "
                          "padz=%.4f fc=%s" % (
                              _ca, k, _qq[6], _fg[1], _pp[2],
                              min(G.pad_bottom_z("L"), G.pad_bottom_z("R")),
                              _np.round(_fg[0], 4)), flush=True)
        for _ in range(20):
            G.stepc(wt, 0.82)
            tick()
        wt_h = wt.copy()
        for k in range(140):
            fcc, gapc, uc, wc = G.face_geom()
            ex = gxy[0] - fcc[0]
            ey = gxy[1] - fcc[1]
            ez = hover_bot - min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
            wt[0] = wt_h[0] + float(_np.clip(ex * 0.5, -0.012, 0.012))
            wt[1] = wt_h[1] + float(_np.clip(ey * 0.5, -0.012, 0.012))
            # 先合后降：合爪 10 拍到位前 z 锁死（开口指不得越过安全下限，
            # 见粗对准处的楔指说明），合到 pre 后才放开 z 伺服。
            _zg = min(1.0, max(0.0, (k - 10) / 10.0))
            wt[2] = wt_h[2] + float(_np.clip(ez * 0.5, -0.012, 0.012)) * _zg
            grip = 0.82 + (P["pre"] - 0.82) * min(1.0, k / 10.0)
            G.stepc(wt, grip)
            tick()
            if _dbg and k % 20 == 0:
                _qq, _, _pp, _ = G.arm.state()
                _jj = _np.asarray(G.art.get_jacobians(), dtype=_np.float64)
                print("[dbg-grasp] h2 k=%3d fq=%.3f gap=%.4f wz=%.4f "
                      "padz=%.4f |Jw|max=%.3f q0-5=%s" % (
                          k, _qq[6], gapc, _pp[2],
                          min(G.pad_bottom_z("L"), G.pad_bottom_z("R")),
                          float(_np.abs(_jj[0, G.arm.jac_idx, :3, :6]).max()),
                          _np.round(_qq[:6], 3)),
                      flush=True)
            if (k > 30 and abs(ex) < 0.0015 and abs(ey) < 0.0015
                    and abs(ez) < 0.0015):
                break
        fcc, gapc, uc, wc = G.face_geom()
        print("[grasp] STAGE hover2 iters=%d fc=%s gap=%.4f zmin=%.4f obj=%s" % (
            k, _np.round(fcc, 4), gapc,
            min(G.pad_bottom_z("L"), G.pad_bottom_z("R")),
            _np.round(G.obj_pose(path), 4)), flush=True)
        if os.environ.get("GRASP_FORENSICS"):
            _pg = G.obj_pose(path)
            print("[fore4] hover2 gxy=%s fc=%s err_xy=%s wt=%s obj=%s" % (
                _np.round(gxy, 4), _np.round(fcc, 4),
                _np.round(fcc[:2] - _np.asarray(gxy), 4),
                _np.round(wt[:3], 4), _np.round(_pg, 4)), flush=True)

        zb_prev, stall = None, 0
        if P.get("thread"):
            q, _, _, _ = G.arm.state()
            G.roll[0] = float(q[5])
            for i in range(60):
                G.stepc(wt, P["pre"] + (thread_fj - P["pre"]) * (i + 1) / 60.0)
                tick()
            wt_t = wt.copy()
            for n in range(200):
                zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
                if zb <= grasp_bot + 0.0005:
                    break
                if zb_prev is not None and (zb_prev - zb) < 0.0001:
                    stall += 1
                    if stall >= 12:
                        print("[grasp] THREAD_STALL zb=%.4f (>%.4f)" % (
                            zb, grasp_bot), flush=True)
                        break
                else:
                    stall = 0
                zb_prev = zb
                fcd, _, _, _ = G.face_geom()
                wt[0] = wt_t[0] + float(_np.clip(0.5 * (gxy[0] - fcd[0]),
                                                 -0.002, 0.002))
                wt[1] = wt_t[1] + float(_np.clip(0.5 * (gxy[1] - fcd[1]),
                                                 -0.002, 0.002))
                wt[2] -= min(0.0015, zb - grasp_bot)
                G.stepc(wt, thread_fj)
                tick()
            print("[grasp] STAGE thread iters=%d zL=%.4f zR=%.4f" % (
                n, G.pad_bottom_z("L"), G.pad_bottom_z("R")), flush=True)
            close_from = thread_fj
        else:
            wt_d = wt.copy()
            for n in range(400):
                zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
                if zb <= grasp_bot + 0.0005:
                    break
                if zb_prev is not None and (zb_prev - zb) < 0.0001:
                    stall += 1
                    if stall >= 12:
                        print("[grasp] DESC_STALL zb=%.4f (>%.4f)" % (
                            zb, grasp_bot), flush=True)
                        break
                else:
                    stall = 0
                zb_prev = zb
                fcd, _, _, _ = G.face_geom()
                # ±25mm 面心权限：姿态残差会绕腕轴甩垫 20-40mm，±4mm 补不回
                # （v7 tube1p5/cryovial 横漂 30mm 后空中合拢）；位置式锚定
                # wt_d 不积误差。
                wt[0] = wt_d[0] + float(_np.clip(0.5 * (gxy[0] - fcd[0]),
                                                 -0.025, 0.025))
                wt[1] = wt_d[1] + float(_np.clip(0.5 * (gxy[1] - fcd[1]),
                                                 -0.025, 0.025))
                wt[2] -= min(0.0015, zb - grasp_bot)
                G.stepc(wt, P["pre"])
                tick()
                if n % 20 == 0:
                    print("[grasp]   desc %3d padz=%.4f fc=%s obj=%s" % (
                        n, zb, _np.round(fcd, 4),
                        _np.round(G.obj_pose(path), 4)), flush=True)
            print("[grasp] STAGE descend iters=%d zL=%.4f zR=%.4f" % (
                n, G.pad_bottom_z("L"), G.pad_bottom_z("R")), flush=True)
            q, _, _, _ = G.arm.state()
            G.roll[0] = float(q[5])
            close_from = P["pre"]

        # 合爪前爪垫碰撞面真值校正（straddle）：FK 垫底模型与 PhysX 射线
        # 实测差 8–45mm（push 姿态 PADZRAY fk 0.8883 vs 0.8924/0.9096；
        # tube50 cad11z FK 0.9423 带内合爪全空、探针证实管身碰撞带在
        # 0.9003–0.9779 而爪面碰撞带不在此高度）。向上射线在预张开状
        # 态逐侧量真实垫底（取每侧各偏移的最小命中，两侧均值对准
        # grasp_bot，允许两侧不对称）。校正后 ADAPT 的 z 伺服目标改用
        # 校正姿态的 FK 读数 _z_tgt，防止把校正拉回。
        _z_tgt = grasp_bot
        if P.get("straddle"):
            _fc9, _gp9 = G.face_geom()[0], G.face_geom()[1]
            _fw9 = G.face_geom()[3]
            _fu9 = G.face_geom()[2]
            if os.environ.get("PADZ_GRID"):
                # 开放姿态垫体真实覆盖探针：cad12b 证明 w 向偏移列全空
                # （垫体沿 u 分开 ±gap/2），此网格扫 (u,w) 找垫底
                print("[grasp] GRID fc=%s gap=%.4f u=%s w=%s" % (
                    _np.round(_fc9, 4), float(_gp9), _np.round(_fu9, 3),
                    _np.round(_fw9, 3)), flush=True)
                for _ug in (0.006, 0.014, 0.022, 0.030, 0.038, 0.046,
                            0.054, 0.062, 0.070):
                    for _wg in (-0.020, -0.010, 0.0, 0.010, 0.020):
                        for _sg in (-1.0, 1.0):
                            _ox9 = (float(_fc9[0])
                                    + float(_fu9[0]) * _sg * _ug
                                    + float(_fw9[0]) * _wg)
                            _oy9 = (float(_fc9[1])
                                    + float(_fu9[1]) * _sg * _ug
                                    + float(_fw9[1]) * _wg)
                            _pg9, _hg9 = _ray((_ox9, _oy9, 0.8790),
                                              (0.0, 0.0, 1.0), 0.30)
                            if _hg9 is not None:
                                print("[grasp] GRID u=%s%.3f w=%+.3f "
                                      "hit=%s@%.4f" % (
                                          "+" if _sg > 0 else "-", _ug,
                                          _wg, _pg9, float(_hg9[2])),
                                      flush=True)
            _side9 = []
            _top9 = []
            for _s9 in (-1.0, 1.0):
                _zs9 = []
                _ts9 = []
                for _o9 in (0.002, 0.008, 0.014):
                    _u9 = float(_gp9) / 2.0 + _o9
                    for _w9 in (-0.012, 0.0, 0.012):
                        # 起点 0.8790：tube50 坐 TubeRack 治具，架碰撞面
                        # 0.8779 高于旧起点 0.8748 → 全部射线被架板截胡
                        # （cad12b GRID 全列 collision_066@0.8779）。只认
                        # fingertip：inner_finger 底面高 ~30mm 是假真值。
                        _cx9 = (float(_fc9[0]) + float(_fu9[0]) * _s9 * _u9
                                + float(_fw9[0]) * _w9)
                        _cy9 = (float(_fc9[1]) + float(_fu9[1]) * _s9 * _u9
                                + float(_fw9[1]) * _w9)
                        _pp9, _hh9 = _ray((_cx9, _cy9, 0.8790),
                                          (0.0, 0.0, 1.0), 0.30)
                        if _hh9 is not None and _pp9 and (
                                "fingertip" in _pp9):
                            _zs9.append(float(_hh9[2]))
                            # 顶面：同列向下射线，量指尖立高
                            _pd9, _hd9 = _ray((_cx9, _cy9, 1.1500),
                                              (0.0, 0.0, -1.0), 0.30)
                            if (_hd9 is not None and _pd9
                                    and "fingertip" in _pd9):
                                _ts9.append(float(_hd9[2]))
                _side9.append(min(_zs9) if _zs9 else None)
                _top9.append(max(_ts9) if _ts9 else None)
            print("[grasp] PADZ_CORR sides=%s tops=%s" % (
                ["%.4f" % v if v else "n/a" for v in _side9],
                ["%.4f" % v if v else "n/a" for v in _top9]), flush=True)
            _ok9 = [v for v in _side9 if v is not None]
            if _ok9 and P.get("padz_corr", True):
                _zb9 = float(_np.mean(_ok9))
                # 垫带对螺纹带：tube50 颈带 0.9779–0.9875 无碰撞体（螺纹
                # 自 0.9875 起）——旧目标 rim−0.016→垫底 0.9808，内面只
                # 蹭螺纹最下缘，ADAPT 合到底 lag 仅 0.02（cad12c GRIPFAIL
                # 全合空握）。垫内面中心对实心带中心 0.9550（实心带
                # [0.9319 架环顶, 0.9778 真管顶]）；顶面缺失回退计划带。
                _ctr9 = [(b + t) / 2.0 for b, t in zip(_side9, _top9)
                         if b is not None and t is not None]
                if _ctr9:
                    _corr9 = float(_np.clip(
                        0.9550 - float(_np.mean(_ctr9)), -0.045, 0.035))
                else:
                    _corr9 = float(_np.clip(grasp_bot - _zb9, -0.035, 0.035))
                for _ in range(30):
                    wt[2] += _corr9 / 30.0
                    G.stepc(wt, P["pre"])
                    tick()
                _fk9 = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
                _z_tgt = float(_fk9)
                print("[grasp] PADZ_CORR mean=%.4f corr=%+.4f fk_after=%.4f"
                      % (_zb9, _corr9, _fk9), flush=True)
            elif not _ok9:
                print("[grasp] PADZ_CORR 无指体命中，跳过（用 FK）",
                      flush=True)

        # 合爪前重取物体位姿基线：physx 位姿读取在热身前后会换参考
        # （dish100 实测同一盘从 [-1.6,-1.5] 变 [-1.67,-1.5185]，相机跟拍
        # 未动即物体未动），跨阶段拿旧 op0 做世界 xy 伺服等于追幻影漂移。
        opb = G.obj_pose(path)
        if opb is None:
            opb = op0
        # 一次性重定基（±8mm 界内）：位姿读取会在热身前后翻参考（dish 实测
        # 同件 70mm 跳变而相机证物未动），位移只补一次；逐拍跟随会把读取
        # 噪声持续喂进高摩擦握持（tube1p5 settle 被拖 24mm）。
        _d_ = _np.clip(_np.asarray(opb[:2]) - _np.asarray(op0[:2]),
                       -0.008, 0.008)
        gxy = _np.asarray(gxy, dtype=float) + _d_

        # 倾斜瞄准（cad12j）：tube50 在架内绕底 ~4.2° 倾斜，fc 只对根 xy
        # → 垫带高度的真实轴心偏 4–5mm → 单侧颈肩楔挂、carry 混沌
        # （cad11x/g/h/i 滑 0.06–0.51）。读四元数主轴，把瞄准中心平移到
        # 垫带高度（_z_tgt+0.006）的真实轴心，位移 ±15mm 内一次生效。
        if P.get("straddle") and P.get("tilt_aim", True):
            _ax = G.obj_axis_xy(path, float(_z_tgt) + 0.006)
            if _ax is not None:
                _axy, _tilt = _ax
                _sh = _np.clip(_axy - _np.asarray(opb[:2], dtype=float),
                               -0.015, 0.015)
                _shl = float(_np.hypot(_sh[0], _sh[1]))
                _tdeg = float(_np.degrees(_np.arctan(_tilt)))
                if _shl > 0.0015:
                    gxy = gxy + _sh
                    print("[grasp] TILT_AIM obj_xy=(%.4f,%.4f) axis_xy="
                          "(%.4f,%.4f) shift=(%+.1f,%+.1f)mm tilt=%.2f°"
                          % (opb[0], opb[1], _axy[0], _axy[1],
                             _sh[0] * 1e3, _sh[1] * 1e3, _tdeg), flush=True)
                else:
                    print("[grasp] TILT_AIM shift=%.1fmm 忽略 tilt=%.2f°"
                          % (_shl * 1e3, _tdeg), flush=True)
            else:
                print("[grasp] TILT_AIM 无姿态读数，跳过", flush=True)

        # 顶截面双轴定心（cad12m）：管绕底可倾，RB 位姿原点在管底——瞄准
        # 必须用垫带高度的真壁线。开爪态从 fc±18mm 向心四向对射，u/w 两轴
        # 中点即管顶截面圆心；平移到该圆心做合爪期 xy 伺服目标。
        if P.get("straddle") and P.get("topcen", True):
            _tc = G.topcen(float(_z_tgt) + 0.008)
            _ok2 = [t for t in _tc if t[0] is not None and t[1] is not None]
            if _ok2:
                _cum = float(_np.mean([t[0] for t in _ok2]))
                _cwm = float(_np.mean([t[1] for t in _ok2]))
                _fgc = G.face_geom()
                _shv = (_np.asarray(_fgc[2], dtype=float)[:2] * (_cum * 1e-3)
                        + _np.asarray(_fgc[3], dtype=float)[:2] * (_cwm * 1e-3))
                _shv = _np.clip(_shv, -0.012, 0.012)
                gxy = _np.asarray(gxy, dtype=float) + _shv
                _tilt2 = 0.0
                if len(_tc) == 2 and None not in _tc[0] and None not in _tc[1]:
                    _du2 = _tc[1][0] - _tc[0][0]
                    _dw2 = _tc[1][1] - _tc[0][1]
                    _tilt2 = float(_np.degrees(
                        _np.arctan(_np.hypot(_du2, _dw2) / 12.0)))
                print("[grasp] TCEN u=%+.1f w=%+.1f mm (n=%d) shift=(%+.1f,"
                      "%+.1f)mm tilt2=%.2f°" % (
                          _cum, _cwm, len(_ok2),
                          _shv[0] * 1e3, _shv[1] * 1e3, _tilt2), flush=True)
            else:
                print("[grasp] TCEN 双轴壁线不全 slices=%s，跳过" % (
                    _tc,), flush=True)

        def _topmap(tag):
            # 俯视网格占位图（GRASP_PROF）：u/w ±45mm、3mm 步长从上向下打
            # 射线，分类 F=指体 T=管 R=架。cad12j 四元数倾 1.56° 与合爪后
            # 射线 −6mm 偏轴矛盾，说明有未测维度（w 轴从未量过）。同打
            # 物体 RB 在 (u,w) 系的相对坐标，直接对表质心。
            _fc, _gp, _uu, _ww = G.face_geom()
            print("[prof] TOPMAP %s fc=%s u=%s w=%s gap=%.4f" % (
                tag, _np.round(_fc, 4), _np.round(_uu, 3),
                _np.round(_ww, 3), _gp), flush=True)
            _ob = G.obj_pose(path)
            if _ob is not None:
                _dx = float(_ob[0]) - float(_fc[0])
                _dy = float(_ob[1]) - float(_fc[1])
                _ou = (_dx * float(_uu[0]) + _dy * float(_uu[1])) * 1e3
                _ow = (_dx * float(_ww[0]) + _dy * float(_ww[1])) * 1e3
                print("[prof] %s objrel u=%+.1f w=%+.1f (RB xy)" % (
                    tag, _ou, _ow), flush=True)
            _tc, _fc2 = [], []
            for _wi in range(15, -16, -1):
                _wv = _wi * 0.003
                _ln = []
                for _ui in range(-15, 16):
                    _uv = _ui * 0.003
                    _ox = (float(_fc[0]) + float(_uu[0]) * _uv
                           + float(_ww[0]) * _wv)
                    _oy = (float(_fc[1]) + float(_uu[1]) * _uv
                           + float(_ww[1]) * _wv)
                    _pp, _hh = _ray((_ox, _oy, 1.0500),
                                    (0.0, 0.0, -1.0), 0.30)
                    if _hh is None:
                        _ln.append('.')
                    elif _pp and ('fingertip' in _pp
                                  or 'inner_finger' in _pp):
                        _ln.append('F')
                        _fc2.append((_uv, _wv))
                    elif _pp and ('TubeWithCap' in _pp
                                  or '/Tube/Tube' in _pp):
                        _ln.append('T')
                        _tc.append((_uv, _wv))
                    elif _pp and 'Rack' in _pp:
                        _ln.append('R')
                    else:
                        _ln.append('?')
                print("[prof] %s %+.3f %s" % (tag, _wv,
                                              ''.join(_ln)), flush=True)
            for _nm, _cells in (('T', _tc), ('F', _fc2)):
                if _cells:
                    _au = _np.mean([c[0] for c in _cells]) * 1e3
                    _aw = _np.mean([c[1] for c in _cells]) * 1e3
                    _mu = (min(c[0] for c in _cells) * 1e3,
                           max(c[0] for c in _cells) * 1e3)
                    _mw = (min(c[1] for c in _cells) * 1e3,
                           max(c[1] for c in _cells) * 1e3)
                    print("[prof] %s %s-centroid u=%+.1f w=%+.1f "
                          "n=%d uext=[%+.1f,%+.1f] wext=[%+.1f,%+.1f]" % (
                              tag, _nm, _au, _aw, len(_cells),
                              _mu[0], _mu[1], _mw[0], _mw[1]), flush=True)
                else:
                    print("[prof] %s %s-centroid n=0" % (tag, _nm),
                          flush=True)

        def _axis4(tag, zq):
            # 抓取高度水平四向壁线：u± / w± 各一对 150mm 对射，打印每侧
            # 首个命中 prim 尾名与相对 fc 的轴向坐标（mm）。
            _fc, _gp, _uu, _ww = G.face_geom()
            for _ax, _nm in ((_uu, 'u'), (_ww, 'w')):
                _out = []
                for _s in (-1.0, 1.0):
                    _ox = float(_fc[0]) - float(_ax[0]) * _s * 0.150
                    _oy = float(_fc[1]) - float(_ax[1]) * _s * 0.150
                    _pp, _hh = _ray((_ox, _oy, zq),
                                    (float(_ax[0]) * _s,
                                     float(_ax[1]) * _s, 0.0), 0.30)
                    if _hh is not None:
                        _dv = (((float(_hh[0]) - _ox) * float(_ax[0])
                                + (float(_hh[1]) - _oy) * float(_ax[1]))
                               - 0.150 * _s) * 1e3
                        _out.append('%s%s %s @%+.1f' % (
                            '+' if _s > 0 else '-', _nm,
                            (_pp or '?')[-24:], _dv))
                    else:
                        _out.append('%s%s none' % (
                            '+' if _s > 0 else '-', _nm))
                print("[prof] AXIS4 %s z%.3f %s" % (
                    tag, zq, ' | '.join(_out)), flush=True)

        if os.environ.get("GRASP_PROF") and P.get("straddle"):
            _topmap("OPEN")
            _axis4("OPEN", 0.950)
            _axis4("OPEN", 0.965)

        # 横向射线定中（straddle）：开爪态 ±u 对射量真管壁。cad12g fore3
        # 合爪态只剩单侧可见：真管轴偏 fc −5.4mm、垫面横插管壁、夹持全靠
        # 颈肩单侧楔挂——v6 侥幸全过 / cad11x 滑 0.51 / cad12g 滑 0.0601
        # 同源（横向数毫米混沌 + 楔挂）。开爪态两壁均无遮挡：近壁坐标即
        # fc 系 u 坐标（rel 公式已归一），中点=真管轴。把 fc 伺服到中点、
        # 同步平移 gxy（合爪期 xy 伺服目标），两遍自纠。
        if P.get("straddle") and P.get("latcen", True):
            _lu_tot = 0.0
            for _lpass in range(2):
                _fg = G.face_geom()
                _lfc, _luf = _fg[0], _fg[2]
                _zr = float(_np.clip(_z_tgt + 0.012, 0.9340, 0.9700))
                _cc = [None, None]
                _pr = []
                for _lix, _sg in enumerate((-1.0, 1.0)):
                    # 起点 ±20mm：cad12h 首版 ±34mm 落在指部凸包内（probe7
                    # 实测指碰撞体 |u|≥30mm），PhysX 起点在体内返回距离 0
                    # 被 "Tube" 过滤拒掉 → 双壁全空。管壁最远 19mm（偏心
                    # 5mm+Ø28），20mm 起点仍在爪腔空档。
                    _ox = float(_lfc[0]) - float(_luf[0]) * _sg * 0.020
                    _oy = float(_lfc[1]) - float(_luf[1]) * _sg * 0.020
                    _pp, _hh = _ray((_ox, _oy, _zr),
                                    (float(_luf[0]) * _sg,
                                     float(_luf[1]) * _sg, 0.0), 0.06)
                    _pr.append((_pp or "-")[-24:])
                    if _hh is not None and _pp and ("Tube" in _pp):
                        _du = ((float(_hh[0]) - _ox) * float(_luf[0])
                               + (float(_hh[1]) - _oy) * float(_luf[1]))
                        _cc[_lix] = (_du - 0.020 * _sg) * 1e3
                if _cc[0] is not None and _cc[1] is not None:
                    # _cc[0] 是 sg=−1（自 +u 侧向 −u 射）命中 = +u 壁坐标，
                    # _cc[1] 是 −u 壁 → span = c0−c1 为正（cad12i 旧符号
                    # c1−c0 恒负 −27.6，闸门恒拒）。
                    _span = _cc[0] - _cc[1]
                    _ctr = 0.5 * (_cc[0] + _cc[1])
                    print("[grasp] LATCEN p%d c-=%+.1f c+=%+.1f "
                          "ctr=%+.1fmm span=%.1fmm" % (
                              _lpass, _cc[0], _cc[1], _ctr, _span), flush=True)
                    if not (18.0 <= _span <= 42.0) or abs(_ctr) > 25.0:
                        print("[grasp] LATCEN 闸门不过，跳过", flush=True)
                        break
                    if abs(_ctr) < 0.8:
                        break
                    for _ in range(20):
                        wt[0] += float(_luf[0]) * _ctr * 1e-3 / 20.0
                        wt[1] += float(_luf[1]) * _ctr * 1e-3 / 20.0
                        G.stepc(wt, P["pre"])
                        tick()
                    gxy = gxy + _np.asarray(_luf, dtype=float)[:2] * (
                        _ctr * 1e-3)
                    _lu_tot += _ctr
                else:
                    print("[grasp] LATCEN 缺壁命中 p%d %s prims=%s，跳过" % (
                        _lpass, _cc, _pr), flush=True)
                    break

        # 2) 合爪A：pre/thread→close，z 修正 ≤12mm，面心 xy 伺服
        #    位置式：wt = wt_c + 有界面心修正（±2mm/tick）。
        #    增量累加版会把恒定偏差积成目标漂移（tube50 settle 40 tick 漂 68mm）。
        #    straddle 自适应合爪：官方爪的 fj→物理间隙表在 straddle 姿态与
        #    真实指面不符（模型 2.9mm vs 射线实测垫体 8–32mm 并存），固定
        #    cmd 全押混沌敏感区（同参一次 lift+74.7 一次 +43.4→滑 0.51）。
        #    改为 0.02/步收拢 + 双信号监测：物体位移 ≥1.5mm(z 2mm) 或
        #    fj 滞后 ≥0.05 即判接触，停在首触点回退 0.01 保持——绕开间隙
        #    模型，指面自己"摸着"物体停。cap=close+0.02 给接触留余量。
        zcorr = 0.0
        close_n = int(P.get("close_frames", 120))
        wt_c = wt.copy()
        _adapt = bool(P.get("straddle")) and bool(P.get("adapt", True))
        _op_c0 = G.obj_pose(path)
        if _op_c0 is None:
            _op_c0 = opb
        _fj_cap = min(close_fj + 0.06, 0.84) if _adapt else close_fj
        _contact = None
        _nstep = 0
        _dmov = _zmov = _lag = 0.0
        _fj_step = close_from
        _sus = 0
        _dlast = 0.0
        if _adapt:
            while _fj_step < _fj_cap - 1e-6:
                _fj_step = min(_fj_step + 0.02, _fj_cap)
                _nstep += 1
                for _i in range(10):
                    zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
                    dzc = float(_np.clip(_z_tgt - zb, -0.0015, 0.0015))
                    if abs(zcorr + dzc) <= 0.012:
                        wt[2] += dzc
                        zcorr += dzc
                    fcd, _, _, _ = G.face_geom()
                    wt[0] = wt_c[0] + float(_np.clip(0.5 * (gxy[0] - fcd[0]),
                                                     -0.008, 0.008))
                    wt[1] = wt_c[1] + float(_np.clip(0.5 * (gxy[1] - fcd[1]),
                                                     -0.008, 0.008))
                    G.stepc(wt, _fj_step)
                    tick()
                _qq, _, _, _ = G.arm.state()
                _lag = _fj_step - float(_qq[G.arm.grip_idx])
                _op_c = G.obj_pose(path)
                if _op_c is not None and float(_np.linalg.norm(
                        _np.asarray(_op_c[:2]) - _np.asarray(_op_c0[:2]))) > 0.080:
                    # 启动期 physx rigidBodyTransformation 丢路径会吐坏读，
                    # 单拍跳 >80mm 不可能是垫推出来的
                    _op_c = None
                if _op_c is not None and _nstep <= 3:
                    # 起始 3 步只刷基线：下降残留/坏读的 z 瞬态
                    # （cad11y tube50 step1 zmov 2.8mm 误触发 → 空合）
                    _op_c0 = _op_c.copy()
                    continue
                if _op_c is not None:
                    _dmov = float(_np.linalg.norm(
                        _np.asarray(_op_c[:2]) - _np.asarray(_op_c0[:2])))
                    _zmov = abs(float(_op_c[2]) - float(_op_c0[2]))
                # 逐块增长判据：真接触=位移随合爪块块增长（每块 ≥0.5mm）。
                # 旧"相对基线绝对位移 ≥1.5mm"会被下降残渣一次性 2.6mm 跳
                # 变永久喂饱 _sus（基线只在步 ≤3 刷新）→ 合爪在真壁触前
                # 被提前叫停（cad12e touchmove cmd 0.745 lag 0.003，v6 定版
                # 真壁在 ~0.80）。
                _dinc = _dmov - _dlast
                _dlast = _dmov
                if _dinc >= 0.0005 or _lag >= 0.05:
                    _sus += 1
                elif _dinc < 0.0001:
                    _sus = 0
                # 压紧式合爪：首触（sus 信号）只轻搭，lift 空握（cad11z
                # tube50 hold 0.545 / 实 fj 0.504：微抬 dz 0.7mm）。继续
                # 收拢到 fj 滞后 ≥0.10（实压建立）再停；物体被推走 >8mm
                # 则不追压，按当前停。
                if _lag >= 0.10:
                    _contact = _fj_step
                    print("[grasp] ADAPT press cmd=%.3f lag=%.3f dmov=%.4f "
                          "zmov=%.4f step=%d sus=%d" % (
                              _fj_step, _lag, _dmov, _zmov, _nstep, _sus),
                          flush=True)
                    break
                if _dmov >= 0.008:
                    _contact = _fj_step
                    print("[grasp] ADAPT shove cmd=%.3f lag=%.3f dmov=%.4f"
                          " step=%d" % (
                              _fj_step, _lag, _dmov, _nstep),
                          flush=True)
                    break
                # 持续触移=轻触实锤：管被垫稳步推离（位移块块增长 ≥0.5mm，
                # 见 _dinc 注释）。连续 3 块即停爪保持，微抬验握兜底。
                if _sus >= 3:
                    _contact = _fj_step
                    print("[grasp] ADAPT touchmove cmd=%.3f lag=%.3f "
                          "dmov=%.4f step=%d" % (
                              _fj_step, _lag, _dmov, _nstep), flush=True)
                    break
            if _contact is not None:
                # 不回退：回退 0.01 直接丢壁（cad11y reservoir 回退后
                # lift dz=0、carry 滑 1.09m）。首触保持 + 微抬验握兜底。
                hold_fj = _contact
            else:
                hold_fj = _fj_cap
                print("[grasp] ADAPT nocontact cmd=%.3f dmov=%.4f lag=%.3f"
                      % (_fj_step, _dmov, _lag), flush=True)
        else:
            for i in range(1, close_n + 1):
                grip = close_from + (close_fj - close_from) * i / float(close_n)
                zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
                dzc = float(_np.clip(_z_tgt - zb, -0.0015, 0.0015))
                if abs(zcorr + dzc) <= 0.012:
                    wt[2] += dzc
                    zcorr += dzc
                fcd, _, _, _ = G.face_geom()
                wt[0] = wt_c[0] + float(_np.clip(0.5 * (gxy[0] - fcd[0]),
                                                 -0.008, 0.008))
                wt[1] = wt_c[1] + float(_np.clip(0.5 * (gxy[1] - fcd[1]),
                                                 -0.008, 0.008))
                G.stepc(wt, grip)
                tick()
                if i % 40 == 0:
                    _fc_, _gp_, _, _ = G.face_geom()
                    print("[grasp]   closeA %3d grip=%.3f gap=%.4f fc=%s "
                          "obj=%s" % (
                              i, grip, _gp_, _np.round(_fc_, 4),
                              _np.round(G.obj_pose(path), 4)), flush=True)
            hold_fj = close_fj
        for _ in range(40):
            zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
            dzc = float(_np.clip(_z_tgt - zb, -0.0015, 0.0015))
            if abs(zcorr + dzc) <= 0.012:
                wt[2] += dzc
                zcorr += dzc
            if _adapt and _contact is not None:
                # 首触时物体可能被推离 8mm（reservoir cad11y），保持期
                # 按活体中心回中，恢复对称跨夹
                _oc = G.obj_pose(path)
                if _oc is not None:
                    fcd, _, _, _ = G.face_geom()
                    wt[0] += float(_np.clip(0.5 * (float(_oc[0]) - fcd[0]),
                                            -0.002, 0.002))
                    wt[1] += float(_np.clip(0.5 * (float(_oc[1]) - fcd[1]),
                                            -0.002, 0.002))
            G.stepc(wt, hold_fj)
            tick()
        q, qd, wps, wqs = G.arm.state()
        fj_block = float(q[G.arm.grip_idx])
        _fcg, _gapg, _, _ = G.face_geom()
        print("[grasp] STAGE settle fj=%.4f (cmd %.3f) gap=%.4f fc=%s "
              "obj=%s zL=%.4f zR=%.4f" % (
                  fj_block, hold_fj, _gapg, _np.round(_fcg, 4),
                  _np.round(G.obj_pose(path), 4),
                  G.pad_bottom_z("L"), G.pad_bottom_z("R")), flush=True)
        # 取证（straddle）：真钳中线横向定位——沿 u 轴从 fc 两侧 150mm
        # 对射，两垫外侧前沿命中点的中点 = 合爪中平面。与 fc 的偏移即
        # 面心模型在 straddle 姿态的横向谎言。cad12f：管 Ø28 在结构止点
        # 0.8197 仍零夹持、dmov 3.2mm 不增长——若中线偏 ≥15mm 即"垫合
        # 在管旁"实锤（下降伺服把 fc 对准了管，但真钳在别处）。
        if os.environ.get("GRASP_FORENSICS") and P.get("straddle"):
            _fgf = G.face_geom()
            _fcf, _uff = _fgf[0], _fgf[2]
            _mid = []
            for _zf in (0.9500, 0.9650):
                _rls = []
                for _sgf in (-1.0, 1.0):
                    _of = (float(_fcf[0]) - float(_uff[0]) * _sgf * 0.150,
                           float(_fcf[1]) - float(_uff[1]) * _sgf * 0.150,
                           _zf)
                    _pf, _hf = _ray(
                        _of, (float(_uff[0]) * _sgf,
                              float(_uff[1]) * _sgf, 0.0), 0.30)
                    if _hf is not None:
                        _du = ((float(_hf[0]) - _of[0]) * float(_uff[0])
                               + (float(_hf[1]) - _of[1]) * float(_uff[1]))
                        _rlm = (_du - 0.150 * _sgf) * 1e3
                        _rls.append(_rlm)
                        print("[fore3] straddle z%.3f %s %s rel=%+.1fmm" % (
                            _zf, "-u" if _sgf > 0 else "+u",
                            (_pf or "?")[-26:], _rlm), flush=True)
                if len(_rls) == 2:
                    _mid.append(0.5 * (_rls[0] + _rls[1]))
            if _mid:
                print("[fore3] straddle clampmid vs fc = %+.1fmm" % (
                    sum(_mid) / len(_mid)), flush=True)
        if os.environ.get("GRASP_PROF") and P.get("straddle"):
            _topmap("CLOSED")
            _axis4("CLOSED", 0.950)
        # 微抬验握：+3mm 试探（长探会把件沿指面棘轮上推——cad11z tube50
        # 3×6mm 把管顶到指背，carry off 68mm、place 下不来）。未跟随则
        # 加深 0.03 再试一次；仍失败释放撤离，不做假搬。
        if _adapt:
            _gok = False
            # 4 档 ×0.02 加深（上限 0.81）：v6 定版真壁在 cmd≈0.80 附近
            # 才建立夹持（cad12e 0.745/0.775 两次空握、0.805 加深后未再
            # 实测）——加深必须覆盖 0.80 并每一档真抬一次。
            for _try in range(4):
                q, qd, wv, _wq = G.arm.state()
                _o0 = G.obj_pose(path)
                for _i in range(12):
                    wv[2] += 0.00025
                    G.stepc(wv, hold_fj)
                    tick()
                _o1 = G.obj_pose(path)
                _dzg = 0.0 if (_o0 is None or _o1 is None) else \
                    float(_o1[2]) - float(_o0[2])
                print("[grasp] GRIPCHK try=%d hold=%.3f dz=%+.4f" % (
                    _try, hold_fj, _dzg), flush=True)
                if _dzg >= 0.0010:
                    _gok = True
                    break
                hold_fj = min(hold_fj + 0.02, 0.81)
                for _i in range(12):
                    wv[2] -= 0.00025
                    G.stepc(wv, hold_fj)
                    tick()
                for _i in range(20):
                    G.stepc(wv, hold_fj)
                    tick()
            if not _gok:
                print("[grasp] GRIPFAIL hold=%.3f dz=%.4f → 释放撤离" % (
                    hold_fj, _dzg), flush=True)
                for _ in range(25):
                    G.stepc(wv, 0.0)
                    tick()
                for _ in range(40):
                    wv[2] += 0.001
                    G.stepc(wv, 0.0)
                    tick()
                _of = G.obj_pose(path)
                print("[grasp] DONE %-20s fj_block=%.4f obj_final=%s "
                      "dz_total=%+.4f" % (
                          name, -1.0,
                          _np.round(_of, 4) if _of is not None else "None",
                          (float(_of[2]) - float(op0[2]))
                          if _of is not None else 0.0), flush=True)
                return None
            q, qd, wp2, _wq2 = G.arm.state()
            wt[:] = wp2
            close_fj = hold_fj
        if os.environ.get("GRASP_GEOMDIAG") == "1":
            try:
                import omni.usd as _ou
                from pxr import Usd as _Usd, UsdGeom as _UG
                _st = _ou.get_context().get_stage()
                _tc = _Usd.TimeCode.Default()

                def _locM(pr):
                    try:
                        return _np.array(
                            _UG.Xformable(pr).GetLocalTransformation(_tc))
                    except Exception:
                        return _np.eye(4)

                def _chainM(pr, root):
                    _M = _np.eye(4)
                    _cur = pr
                    for _ in range(32):
                        if _cur is None:
                            break
                        if str(_cur.GetPath()) == root:
                            return _M, True
                        _M = _locM(_cur) @ _M
                        _cur = _cur.GetParent()
                    return _M, False

                def _meshPts(pr):
                    _pts = _UG.Mesh(pr).GetPointsAttr().Get()
                    if not _pts:
                        return None
                    return _np.array([[p[0], p[1], p[2]] for p in _pts],
                                     dtype=_np.float64)

                # 物体点云：手工链乘到刚体帧，再用物理位姿合成世界系
                # （USD 世界变换对动态刚体是陈旧快照，不可用）
                _rc = G.physx.pose(path)
                if _rc is None or _rc[1] is None:
                    raise RuntimeError("physx.pose(%s) unreadable" % path)
                _pb = _np.asarray(_rc[0], dtype=_np.float64)
                _qw, _qx, _qy, _qz = _rc[1]
                _Rb = _quat_R((_qx, _qy, _qz, _qw))
                _tipL = []
                _tipOk = 0
                for _pr in _st.Traverse(_Usd.TraverseInstanceProxies()):
                    _pp2 = str(_pr.GetPath())
                    if not _pp2.startswith(path + "/"):
                        continue
                    if _pr.GetTypeName() != "Mesh":
                        continue
                    _P = _meshPts(_pr)
                    if _P is None:
                        continue
                    _Mm2b, _ok = _chainM(_pr, path)
                    _tipOk += 1 if _ok else 0
                    _tipL.append(_P @ _Mm2b[:3, :3].T + _Mm2b[:3, 3])
                if not _tipL:
                    raise RuntimeError("no tip meshes under %s" % path)
                _tipL = _np.vstack(_tipL)
                _tipW = _tipL @ _Rb.T + _pb
                print("[geod] tip n=%d meshes ok=%d bodypos=%s Wmin=%s Wmax=%s"
                      % (len(_tipL), _tipOk, _np.round(_pb, 4),
                         _np.round(_tipW.min(0), 4),
                         _np.round(_tipW.max(0), 4)), flush=True)
                _fcc, _fgap, _fu, _fw = G.face_geom()
                print("[geod] fc=%s u=%s gap=%.4f" % (
                    _np.round(_fcc, 4), _np.round(_fu, 4), _fgap), flush=True)
                # 物体碰撞网格清单：谁挂了 CollisionAPI、局部/世界 AABB 多大
                for _pr in _st.Traverse(_Usd.TraverseInstanceProxies()):
                    _pp3 = str(_pr.GetPath())
                    if not _pp3.startswith(path + "/"):
                        continue
                    if _pr.GetTypeName() != "Mesh":
                        continue
                    _P3 = _meshPts(_pr)
                    if _P3 is None:
                        continue
                    _ce3 = None
                    if _pr.HasAPI("PhysicsCollisionAPI"):
                        _at3 = _pr.GetAttribute("physics:collisionEnabled")
                        _ce3 = True if _at3 is None else _at3.Get()
                    _Mm3, _ok3 = _chainM(_pr, path)
                    _W3 = ""
                    if _ok3:
                        _B3 = _P3 @ _Mm3[:3, :3].T + _Mm3[:3, 3]
                        _W3 = "Wmin=%s Wmax=%s" % (
                            _np.round((_B3 @ _Rb.T + _pb).min(0), 4),
                            _np.round((_B3 @ _Rb.T + _pb).max(0), 4))
                    print("[geod] objmesh %s col=%s n=%d L%s..%s %s" % (
                        _pp3[len(path) + 1:], _ce3, len(_P3),
                        _np.round(_P3.min(0), 3), _np.round(_P3.max(0), 3),
                        _W3), flush=True)
                _padU = {}
                for _side2, _ln2 in (("L", "left_inner_finger"),
                                     ("R", "right_inner_finger")):
                    _linkP = None
                    for _pr in _st.Traverse(_Usd.TraverseInstanceProxies()):
                        _pp2 = str(_pr.GetPath())
                        if "Gripper2" in _pp2 or "/World/Robot" not in _pp2:
                            continue
                        if _pp2.endswith("/" + _ln2):
                            _linkP = _pr
                    if _linkP is None:
                        print("[geod] %s link missing" % _side2, flush=True)
                        continue
                    _lk = str(_linkP.GetPath())
                    _nms = []
                    for _pr in _st.Traverse(_Usd.TraverseInstanceProxies()):
                        _pp2 = str(_pr.GetPath())
                        if not _pp2.startswith(_lk + "/"):
                            continue
                        if _pr.GetTypeName() != "Mesh":
                            continue
                        _nms.append(_pp2[len(_lk) + 1:])
                    print("[geod] %s meshes(%d): %s" % (
                        _side2, len(_nms), "; ".join(_nms[:6])), flush=True)
                    _padP = []
                    for _pr in _st.Traverse(_Usd.TraverseInstanceProxies()):
                        _pp2 = str(_pr.GetPath())
                        if not _pp2.startswith(_lk + "/"):
                            continue
                        if _pr.GetTypeName() != "Mesh":
                            continue
                        _nm2 = _pp2.split("/")[-1].lower()
                        if ("finger4step" not in _nm2
                                and "fingertipstep" not in _nm2):
                            continue
                        _P = _meshPts(_pr)
                        if _P is None:
                            continue
                        _Mm, _ok = _chainM(_pr, _lk)
                        if not _ok:
                            print("[geod] %s chain broken %s" % (
                                _side2, _pp2), flush=True)
                            continue
                        _padP.append(_P @ _Mm[:3, :3].T + _Mm[:3, 3])
                    if not _padP:
                        print("[geod] %s pad mesh missing under %s" % (
                            _side2, _lk), flush=True)
                        continue
                    _PL = _np.vstack(_padP)
                    _p2, _R2 = G.link_pose(G.iL if _side2 == "L" else G.iR)
                    _PW = _PL @ _R2.T + _p2
                    _pu2 = (_PW - _fcc) @ _fu
                    _padU[_side2] = (float(_pu2.min()), float(_pu2.max()))
                    print("[geod] %s pad n=%d localAABB %s..%s worldAABB %s..%s"
                          % (_side2, len(_PL),
                             _np.round(_PL.min(0), 4),
                             _np.round(_PL.max(0), 4),
                             _np.round(_PW.min(0), 4),
                             _np.round(_PW.max(0), 4)), flush=True)
                    _d2 = ((_PW[:, None, :] - _tipW[None, :, :]) ** 2).sum(2)
                    _ij = _np.unravel_index(int(_d2.argmin()), _d2.shape)
                    print("[geod] %s minDist=%.5f pad_pt=%s tip_pt=%s" % (
                        _side2, float(_np.sqrt(_d2.min())),
                        _np.round(_PW[_ij[0]], 4),
                        _np.round(_tipW[_ij[1]], 4)), flush=True)
                if len(_padU) == 2:
                    print("[geod] truegap=%.4f (L_u末=%+.4f R_u起=%+.4f)" % (
                        _padU["R"][0] - _padU["L"][1],
                        _padU["L"][1], _padU["R"][0]), flush=True)
                # 世界系实测：垫内面 u 图 + 枪头宽度图 + 顶面图
                print("[geod] tip body quat(wxyz)=%s" % (
                    _np.round(_np.asarray(_rc[1]), 5),), flush=True)
                from pxr import PhysicsSchemaTools as _PST2
                import omni.physics.core as _pcx2
                _Qy = _pcx2.get_physics_scene_query_interface()
                # 钳口占用图（cad11r）：fc 出发 ±u / ±w 第一击，z×横向网格
                _fc9, _gp9, _u9, _w9 = G.face_geom()

                def _tag9(_pp9):
                    if _pp9.endswith("/left_fingertip") or \
                            _pp9.endswith("/right_fingertip"):
                        return "F"
                    if _pp9 == path or _pp9.startswith(path + "/"):
                        return "O"
                    if _pp9.endswith("Tip_B04"):
                        return "T"
                    if "Table" in _pp9:
                        return "t"
                    if "base_link" in _pp9 or "wrist" in _pp9:
                        return "B"
                    return "?"
                _agg = (_u9, _w9, "uw")
                _agg2 = (_w9, _u9, "wu")
                for _dirv, _lat, _nmx in (_agg, _agg2):
                    for _zi9 in range(19):
                        _zl9 = float(_fcg[2]) - 0.036 + 0.003 * _zi9
                        _row = []
                        for _lj9 in range(13):
                            _ll9 = -0.024 + 0.004 * _lj9
                            _o = _fc9 + _lat * _ll9
                            _o[2] = _zl9
                            _cell = "--"
                            for _sgn in (1.0, -1.0):
                                _r9, _h9 = _Qy.raycast_closest(
                                    (float(_o[0]), float(_o[1]),
                                     float(_o[2])),
                                    (float(_dirv[0] * _sgn),
                                     float(_dirv[1] * _sgn), 0.0),
                                    0.05, True)
                                if not _r9:
                                    continue
                                _q9 = _np.asarray(_h9.position,
                                                  dtype=float)
                                _d9 = float(_np.linalg.norm(_q9 - _o))
                                _c9 = "%d%s" % (int(round(_d9 * 1000)), _tag9(
                                    _PST2.intToSdfPath(
                                        _h9.rigid_body).pathString))
                                if _cell == "--":
                                    _cell = _c9
                                else:
                                    _cell = _cell + "/" + _c9
                            _row.append(_cell)
                        print("[jaw%s] z=%.4f | %s" % (
                            _nmx, _zl9, " ".join(_row)), flush=True)
                # 世界系垂直体素图：掌/桌 真实足迹（指体被掌遮挡，仅作佐证）
                _vz0 = float(_fcg[2]) + 0.04
                for _yy in [float(opb[1]) - 0.050 + 0.005 * _j4
                            for _j4 in range(21)]:
                    _row = []
                    for _xx in [float(opb[0]) - 0.045 + 0.005 * _i4
                                for _i4 in range(18)]:
                        _r7, _h7 = _Qy.raycast_closest(
                            (float(_xx), float(_yy), _vz0),
                            (0.0, 0.0, -1.0), 0.15, True)
                        if _r7:
                            _pp7 = _PST2.intToSdfPath(
                                _h7.rigid_body).pathString
                            if _pp7.endswith("/left_fingertip"):
                                _ch7 = "L"
                            elif _pp7.endswith("/right_fingertip"):
                                _ch7 = "R"
                            elif _pp7 == path or _pp7.startswith(
                                    path + "/"):
                                _ch7 = "O"
                            elif _pp7.endswith("Tip_B04"):
                                _ch7 = "T"
                            elif "Table" in _pp7:
                                _ch7 = "t"
                            elif ("base_link" in _pp7
                                  or "wrist" in _pp7):
                                _ch7 = "B"
                            else:
                                _ch7 = "?"
                            _row.append("%.3f%s" % (
                                float(_h7.position[2]), _ch7))
                        else:
                            _row.append("-")
                    print("[geod] vox y=%+.3f | %s" % (
                        _yy, " ".join(_row)), flush=True)
                if path.endswith("Tip_B04"):
                    _r5, _h5 = _Qy.raycast_closest(
                        (-1.630, -1.5006, 0.8766), (1.0, 0.0, 0.0),
                        0.05, True)
                    if _r5:
                        print("[geod] tiph +x hit x=%.4f %s" % (
                            float(_h5.position[0]),
                            _PST2.intToSdfPath(_h5.rigid_body).pathString),
                            flush=True)
                    else:
                        print("[geod] tiph +x MISS", flush=True)
                # 手部解剖（cad11q）：4 指链真实原点 + 10 向星扫描体表
                _anat = []
                for _nm9, _i9 in (("Lif", G.iL), ("Rif", G.iR),
                                  ("Ltip", G.iTL), ("Rtip", G.iTR)):
                    if _i9 is None:
                        continue
                    _p9, _ = G.link_pose(_i9)
                    _anat.append((_nm9, _p9.copy()))
                    print("[anat] %s p=%s" % (
                        _nm9, _np.round(_p9, 4)), flush=True)
                _fu9 = _np.asarray(G.face_geom()[2], dtype=float)
                _fw9 = _np.cross(_np.array([0.0, 0.0, 1.0]), _fu9)
                _dirs9 = [("+x", _np.array([1.0, 0.0, 0.0])),
                          ("-x", _np.array([-1.0, 0.0, 0.0])),
                          ("+y", _np.array([0.0, 1.0, 0.0])),
                          ("-y", _np.array([0.0, -1.0, 0.0])),
                          ("+z", _np.array([0.0, 0.0, 1.0])),
                          ("-z", _np.array([0.0, 0.0, -1.0])),
                          ("+u", _fu9), ("-u", -_fu9),
                          ("+w", _fw9), ("-w", -_fw9)]
                for _nm9, _p9 in _anat:
                    for _lb9, _d9 in _dirs9:
                        _o9 = _p9 - _d9 * 0.25
                        _r9, _h9 = _Qy.raycast_closest(
                            (float(_o9[0]), float(_o9[1]), float(_o9[2])),
                            (float(_d9[0]), float(_d9[1]), float(_d9[2])),
                            0.45, True)
                        if _r9:
                            _q9 = _np.asarray(_h9.position, dtype=float)
                            print("[anat] %s %s t=%.3f %s pos=%s" % (
                                _nm9, _lb9,
                                float(_np.linalg.norm(_q9 - _o9)),
                                _PST2.intToSdfPath(
                                    _h9.rigid_body).pathString.split("/")[-1],
                                _np.round(_q9, 4)), flush=True)
                        else:
                            print("[anat] %s %s MISS" % (_nm9, _lb9),
                                  flush=True)
                # 垫体碰撞面实标：每侧 3x3 竖向射线柱图
                for _side2 in ("L", "R"):
                    _p2, _R2 = G.link_pose(G.iL if _side2 == "L" else G.iR)
                    _sy = -1.0 if _side2 == "L" else 1.0
                    for _lx in (-0.007, 0.0, 0.007):
                        for _ly in (0.050, 0.055, 0.060):
                            _pc0 = _p2 + _R2 @ _np.array(
                                [_lx, _sy * _ly, 0.125])
                            _r3, _h3 = _Qy.raycast_closest(
                                (float(_pc0[0]), float(_pc0[1]), 1.30),
                                (0.0, 0.0, -1.0), 0.60, True)
                            if _r3:
                                print("[geod] %s colmap x=%+.3f y=%+.3f "
                                      "z=%.4f col=%s %s" % (
                                          _side2, _lx, _sy * _ly,
                                          float(_h3.position[2]),
                                          _np.round(_pc0, 3),
                                          _PST2.intToSdfPath(
                                              _h3.rigid_body).pathString),
                                      flush=True)
                            else:
                                print("[geod] %s colmap x=%+.3f y=%+.3f MISS"
                                      % (_side2, _lx, _sy * _ly), flush=True)
            except Exception as _e9:
                print("[geod] FAIL %r" % (_e9,), flush=True)
        if os.environ.get("GRASP_FORENSICS") == "1":
            try:
                import omni.physics.core as _pcx
                from pxr import PhysicsSchemaTools as _PST
                _Qx = _pcx.get_physics_scene_query_interface()

                def _ry(o, d, md=0.30):
                    _r, _h = _Qx.raycast_closest(
                        (float(o[0]), float(o[1]), float(o[2])),
                        (float(d[0]), float(d[1]), float(d[2])), md, True)
                    if not _r:
                        return None
                    _pp = _np.asarray(_h.position, dtype=float)
                    _nm = _PST.intToSdfPath(_h.rigid_body).pathString
                    return _pp, _nm
                _u = _np.asarray(G.face_geom()[2], dtype=float)
                _uu = _u / max(float(_np.linalg.norm(_u)), 1e-9)
                _fcz = float(_fcg[2])
                for _dz2 in (0.090, 0.105, 0.120, 0.135, 0.150):
                    _z2 = _fcz - _dz2
                    _row = "[fore] z=%.4f " % _z2
                    for _off in range(-60, 61, 10):
                        _st = _np.asarray(_fcg, dtype=float) + \
                            _uu * (_off / 1000.0)
                        _st[2] = _z2
                        _h2 = _ry(_st, _uu, 0.12)
                        if _h2 is None:
                            _row += "%+03d:. " % _off
                        else:
                            _p2, _n2 = _h2
                            _dist = float((_p2 - _st) @ _uu) * 1000.0
                            _tag2 = "T" if "Tube" in _n2 else (
                                "R" if "Robot" in _n2 else "?")
                            _row += "%+03d:%s%.0f " % (_off, _tag2, _dist)
                    print(_row, flush=True)
                # tip link 姿态（真实抓取姿态下）
                for _nm3 in ("left_fingertip", "right_fingertip"):
                    try:
                        _k3 = G.arm.art.get_link_index(_nm3)
                        _r3 = _np.asarray(G.arm.view.get_link_transforms(),
                                          dtype=_np.float64)[0][_k3]
                        print("[fore] link %s p=%s q=%s" % (
                            _nm3, _np.round(_r3[:3], 4),
                            _np.round(_r3[3:7], 4)), flush=True)
                    except Exception as _e3:
                        print("[fore] link %s EXC %r" % (_nm3, _e3),
                              flush=True)
                # 自下而上 xy 网格：z0=0.874（台面上方、垫底下方）
                _xs = _np.arange(-0.10, 0.101, 0.010)
                for _gy in _np.arange(-0.10, 0.101, 0.010):
                    _row2 = "[fore2] y=%+.3f " % _gy
                    for _gx in _xs:
                        _st2 = (_fcg[0] + _gx, _fcg[1] + _gy, 0.874)
                        _h3 = _ry(_st2, (0, 0, 1), 0.22)
                        if _h3 is None:
                            _row2 += "."
                        else:
                            _p3, _n3 = _h3
                            _tag3 = "T" if "Tube" in _n3 else (
                                "R" if "Robot" in _n3 else
                                ("D" if "table" in _n3.lower() else "?"))
                            _row2 += "%s%.0f." % (_tag3,
                                                  (_p3[2] - 0.874) * 1000)
                    print(_row2, flush=True)
            except Exception as _fe:
                print("[fore] EXC %r" % (_fe,), flush=True)

        # 3) 提升（固定 wt + 可选摆动拔取破楔；物体位移交给 carry 的追踪伺服，
        #    提升段不再读物体位姿——读取翻参考会直接变成握持晃动）
        wig = float(P.get("wiggle", 0.0))
        uw = G.face_geom()[2]   # 摆动沿 u（u 向实测棘轮效果最好；w 向仅 +10mm）
        uw = uw / max(float(_np.linalg.norm(uw)), 1e-9)
        lift_h = max(float(P.get("lift", 0.05)), 0.045)
        lift_n = int(P.get("lift_frames", 120))
        wt_l0 = wt.copy()

        def _lift_step(grip, wg=0.0):
            wt[0] = wt_l0[0] + wg * float(uw[0])
            wt[1] = wt_l0[1] + wg * float(uw[1])
            G.stepc(wt, grip)

        for i in range(1, lift_n + 1):
            wt[2] = wt_l0[2] + lift_h * i / lift_n
            wg = wig * _math.sin(i * _math.pi / 10.0) if wig > 0.0 else 0.0
            _lift_step(close_fj, wg)
            tick()
            if i % 30 == 0:
                print("[grasp]   lift %3d padz=%.4f obj=%s wt=%s" % (
                    i, min(G.pad_bottom_z("L"), G.pad_bottom_z("R")),
                    _np.round(G.obj_pose(path), 4), _np.round(wt, 4)),
                    flush=True)
        for _ in range(20):
            _lift_step(close_fj)
            tick()
        op1 = G.obj_pose(path)
        print("[grasp] STAGE lift obj=%s dz=%+.4f" % (
            _np.round(op1, 4), op1[2] - op0[2]), flush=True)

        # 搬运：横移到目标 xy 上方（物体 xy 伺服 ±4mm/tick；锥形管被平垫
        #    挤出时靠追踪伺服保住握持——第十轮降到 1mm/tick 曾致 tube1p5 滑脱
        #    0.68m，恢复旧值），下放 ±3mm/tick，释放，开爪停留 20 帧，垂直撤 60mm。
        #    全程跟踪 物体−面心 偏移漂移（slip）作判读证据，>5mm 记 SLIP。
        # place_xy：目标 xy 与 oracle 位不同时（躺倒枪头 target(−1.55,−1.3)
        # vs oracle(−1.5,−1.3)，差 50mm > xy_tol 35mm）按 plan 覆盖。
        pxy = _np.asarray(P.get("place_xy", (xyz[0], xyz[1])), dtype=float)
        off_ref, slip = None, 0.0
        _cs = float(P.get("carry_step", 0.004))
        for i in range(600):
            opc = G.obj_pose(path)
            if opc is None:
                break
            offt = opc - G.face_geom()[0]
            if off_ref is None:
                off_ref = offt
            slip = max(slip, float(_np.linalg.norm(offt - off_ref)))
            ex = pxy[0] - opc[0]
            ey = pxy[1] - opc[1]
            if abs(ex) < 0.002 and abs(ey) < 0.002:
                break
            wt[0] += float(_np.clip(0.5 * ex, -_cs, _cs))
            wt[1] += float(_np.clip(0.5 * ey, -_cs, _cs))
            G.stepc(wt, close_fj)
            tick()
        print("[grasp] STAGE carry slip=%.4f%s" % (
            slip, "  <-- SLIP>5mm" if slip > 0.005 else ""), flush=True)
        if P.get("lay_down"):
            # 平放姿态段：工具 z 从竖直(0,0,−1)旋到水平(0,−1,0)（尖端指向
            # −y 空旷桌面），Rstar 列 = [(1,0,0),(0,0,−1),(0,1,0)]，与 LEVEL
            # 的 diag(1,−1,−1) 相差 Rx(−90°)。旋转以腕为轴、自由端扫掠半径
            # ~0.2m，carry 高度腕 z≈1.13 起点自由端 ≥0.93 > 台面 0.88 无碰；
            # 到位后重锁 hold_quat，后续 place 的 stepc 6-DOF 伺服才有新姿态。
            _Rlay = _np.array([[1.0, 0.0, 0.0],
                               [0.0, 0.0, -1.0],
                               [0.0, 1.0, 0.0]])
            _iL2 = G.iTL if G.iTL is not None else G.iL
            _e = _np.zeros(3)
            _it = 0
            for _it in range(240):
                _, _Rl = G.link_pose(_iL2)
                _e = 0.5 * (_np.cross(_Rl[:, 0], _Rlay[:, 0])
                            + _np.cross(_Rl[:, 1], _Rlay[:, 1])
                            + _np.cross(_Rl[:, 2], _Rlay[:, 2]))
                if float(_np.linalg.norm(_e)) < 0.03:
                    break
                _Jm = _np.asarray(G.art.get_jacobians(), dtype=_np.float64)
                _Jr = _Jm[0, G.arm.jac_idx, 3:6, :6]
                _A = _Jr @ _Jr.T + (0.05 ** 2) * _np.eye(3)
                _dq = _Jr.T @ _np.linalg.solve(_A, _e)
                _dn = float(_np.linalg.norm(_dq))
                if _dn > 0.15:
                    _dq *= 0.15 / _dn
                _q, _, _, _ = G.arm.state()
                _qt = _q.copy()
                _qt[:6] = _q[:6] + _dq
                G.art.set_joint_position_targets(_qt.reshape(1, -1))
                tick()
            for _ in range(10):
                tick()
            q, qd, wp, wq = G.arm.state()
            wt = wp.copy()
            G.hold_quat = wq.copy()
            _op = G.obj_pose(path)
            print("[grasp] LAY it=%d err=%.3f obj=%s wt=%s" % (
                _it, float(_np.linalg.norm(_e)),
                _np.round(_op, 4) if _op is not None else "None",
                _np.round(wt, 4)), flush=True)
        rel_dz = float(P.get("release_dz", 0.002))
        # place_z 计划键：物体终态与"站立 oracle 位"不同高时（躺倒枪头），
        # 用绝对放置高覆盖 oracle z，避免从高空落件。
        z_place = float(P["place_z"]) if "place_z" in P else xyz[2] + rel_dz
        _ps = float(P.get("place_step", 0.003))
        for i in range(600):
            opc = G.obj_pose(path)
            if opc is None:
                break
            ez = z_place - opc[2]
            ex = pxy[0] - opc[0]
            ey = pxy[1] - opc[1]
            if abs(ez) < 0.0015 and abs(ex) < 0.002 and abs(ey) < 0.002:
                break
            wt[2] += float(_np.clip(0.5 * ez, -_ps, _ps))
            wt[0] += float(_np.clip(0.5 * ex, -_ps, _ps))
            wt[1] += float(_np.clip(0.5 * ey, -_ps, _ps))
            G.stepc(wt, close_fj)
            tick()
            if i % 25 == 0:
                _oslip = float(_np.linalg.norm(
                    G.obj_pose(path) - G.face_geom()[0]))
                print("[grasp]   plc %3d objz=%.4f ez=%+.4f off=%.4f" % (
                    i, opc[2], ez, _oslip), flush=True)
        print("[grasp] STAGE place obj=%s target=%s" % (
            _np.round(G.obj_pose(path), 4), _np.round(xyz, 4)), flush=True)
        # 放置收敛后先保持夹持静置 20 拍：v4 的 place 段脱手疑与下降
        #    残余摆振叠加释放开爪有关，先让摆动衰减再开爪。
        for _ in range(20):
            G.stepc(wt, close_fj)
            tick()
        # 释放：边开爪边抬升——纯横开时垫面摩擦把轻件沿 u 拖出 46mm（实测
        # tube1p5 判读 FAIL）；边开边升让垫面相对物体竖向滑脱，横向拖拽消失。
        # 官方爪 fj 增大=闭合，张开目标是 0.0（旧 temp 爪表 0.82=张开；
        # smoke10b 用 0.82 当张开→实际越夹越紧，撤退把管带上 50mm 末态 0.9258）。
        for i in range(60):
            wt[2] += 0.012 / 60.0
            G.stepc(wt, close_fj + (0.0 - close_fj) * (i + 1) / 60.0)
            tick()
        for _ in range(20):
            G.stepc(wt, 0.0)
            tick()
        for i in range(60):
            wt[2] += 0.048 / 60.0
            G.stepc(wt, 0.0)
            tick()
        opf = G.obj_pose(path)
        # 诊断：PhysX 位姿与 USD xform 对读（位姿参考翻跳时两者分叉）
        try:
            import omni.usd
            from pxr import Usd, UsdGeom
            _st = omni.usd.get_context().get_stage()
            _pr = _st.GetPrimAtPath(path) if _st else None
            _w = (UsdGeom.XformCache(Usd.TimeCode.Default())
                  .GetLocalToWorldTransform(_pr).ExtractTranslation()
                  if _pr else None)
            print("[grasp] XCHK usd=%s physx=%s" % (
                _np.round(_np.asarray(_w), 4) if _w is not None else "n/a",
                _np.round(opf, 4)), flush=True)
        except Exception as _e:
            print("[grasp] XCHK skip:", _e, flush=True)
        print("[grasp] DONE %-20s fj_block=%.4f obj_final=%s dz_total=%+.4f" % (
            name, fj_block, _np.round(opf, 4), opf[2] - op0[2]), flush=True)
        return None

    def _push_flow(mv, G, path, xyz, op0, P, tick):
        """推挡模式：闭合垫面从目标对侧把物体推到目标 xy。

        皿 Ø89 / 板 80×120 都超过钳口最大开口 84.1mm，物理上夹不了；
        垫是 16mm 宽橡胶面，闭合后当推板：面心保持"物体反目标侧 R+8mm
        −1.5mm 预载"（R 为沿推方向的支撑半径：圆=定值，箱=hx|dx|+hy|dy|），
        逐拍 ≤3mm 追目标；物体 45 拍内位移 <0.3mm 则 PUSH_STALL 如实报。
        """
        name = path.rsplit("/", 1)[-1]
        qh = _np.array(_Q_HOVER, dtype=_np.float64)
        G.art.set_joint_positions(qh.reshape(1, -1))
        G.art.set_joint_position_targets(qh.reshape(1, -1))
        for _ in range(20):
            tick()
        q, qd, wp, wq = G.arm.state()
        wt = wp.copy()

        # 位姿参考在预热后会跳（get_rigidbody_transformation 参考系漂移类，
        # v6 dish 实测启动 op0 与推前实读差 80mm），先实读重建再定推方向；
        # 物体原点可能不在几何中心（皿原点偏置 → 贴原点推 = 偏心受矩 → 无形
        # 自旋让原点画圈 70–130mm，伺服追幻影犁穿），推挡以 bbox 几何中心
        # 为跟踪量：offc 在起步(静止)时由世界 bbox 中心−实读原点捕获一次。
        op_live = G.obj_pose(path)
        if op_live is not None:
            op0 = _np.asarray(op_live, dtype=float)
        _bc0 = _bbox_center(mv.stage, path)
        _offc = _np.zeros(2)
        if _bc0 is not None and op_live is not None:
            _offc = _np.asarray(_bc0[:2], dtype=float) - _np.asarray(
                op0[:2], dtype=float)
            # bbox 是陈旧快照：偏移大得离谱说明快照已失真，退回原点跟踪
            if float(_np.linalg.norm(_offc)) > 0.080:
                _offc = _np.zeros(2)
        print("[grasp] PUSH center offc=%s" % (_np.round(_offc, 4),),
              flush=True)
        g0 = _np.array([xyz[0] - (op0[0] + _offc[0]),
                        xyz[1] - (op0[1] + _offc[1])])
        n0 = float(_np.linalg.norm(g0))
        if n0 < 1e-6:
            print("[grasp] PUSH 目标与物体重合，免推", flush=True)
            return None
        d0 = g0 / n0
        tgt_ang = _math.atan2(float(d0[1]), float(d0[0]))

        def _u_ang():
            return _math.atan2(float(G.face_geom()[2][1]),
                               float(G.face_geom()[2][0]))
        a_prev = _u_ang()
        qc = _np.array(_Q_HOVER, dtype=_np.float64)
        qc[5] += 0.10
        G.art.set_joint_position_targets(qc.reshape(1, -1))
        for _ in range(25):
            tick()
        a1 = _u_ang()
        k = (a1 - a_prev) / 0.10 if abs(a1 - a_prev) > 1e-3 else 1.0
        qc = _np.array(_Q_HOVER, dtype=_np.float64)
        err = _math.atan2(_math.sin(tgt_ang - a1), _math.cos(tgt_ang - a1))
        step = err / k
        it = 0
        while abs(step) > 0.03 and abs(qc[5] - _Q_HOVER[5]) < 1.2 and it < 6:
            qc[5] += step
            G.art.set_joint_position_targets(qc.reshape(1, -1))
            for _ in range(20):
                tick()
            a1 = _u_ang()
            err = _math.atan2(_math.sin(tgt_ang - a1), _math.cos(tgt_ang - a1))
            step = err / k
            it += 1
        q, qd, wp, wq = G.arm.state()
        wt = wp.copy()
        G.roll[0] = float(q[5])
        G.hold_quat = wq.copy()
        print("[grasp] YAWCAL u=%.1f° tgt=%.1f° q5=%.4f it=%d k=%.2f" % (
            _math.degrees(a1), _math.degrees(tgt_ang), qc[5], it, k),
            flush=True)

        def _tip_zs():
            # 指垫真值：fc 两侧 w 向各 4 列上射，只认 fingertip。inner_finger
            # 底面高 ~30mm（cad12b reservoir 环内误采 0.9225 vs 真垫 0.889）
            # → z 伺服把垫压上船顶。返回 [−w, +w] 每侧最小命中 z。
            _fg9 = G.face_geom()
            _fcx, _fwx = _fg9[0], _fg9[3]
            _out = []
            for _s in (-1.0, 1.0):
                _a = []
                for _o in (0.006, 0.010, 0.014, 0.018):
                    _pp, _hh = _ray(
                        (float(_fcx[0]) + float(_fwx[0]) * _s * _o,
                         float(_fcx[1]) + float(_fwx[1]) * _s * _o,
                         0.8748), (0.0, 0.0, 1.0), 0.30)
                    if _hh is not None and _pp and "fingertip" in _pp:
                        _a.append(float(_hh[2]))
                _out.append(min(_a) if _a else None)
            return _out

        shape = P.get("shape", "circle")
        bot_z = _bbox_bot(mv.stage, path)
        top_z = _bbox_top(mv.stage, path)
        if bot_z is None:
            bot_z = float(op0[2])
        if top_z is not None and float(top_z) > bot_z:
            # 推挡高度取件高 40% 并夹在 4–12mm：贴底推（旧 4mm）会蹭台垫、
            # 静摩擦拖死（v6 wellplate 300 拍不动）。push_frac 可调：轻质
            # 高心件（reservoir 船 23mm）推 40% 带=贴顶棱，着力高→翻船
            # （cad12a 三轮 launch 跳 6–15mm、末态 z +47mm 爬上垫面）。
            _pf = float(P.get("push_frac", 0.4))
            push_z = bot_z + min(max(_pf * (float(top_z) - bot_z), 0.004),
                                 0.012)
        else:
            push_z = bot_z + float(P.get("push_z", 0.004))

        def _support(d):
            if shape == "circle":
                return float(P.get("radius", 0.0445))
            return (float(P.get("hx", 0.06)) * abs(float(d[0]))
                    + float(P.get("hy", 0.04)) * abs(float(d[1])))

        fcp, gapp, _, _ = G.face_geom()
        zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
        R0 = _support(d0)
        # 站距 28→12mm：dish/wellplate 旧 descend 点离臂根太远，粗/细 z 都
        # 卡在 0.8950/0.8953（比 push_z+4 高 11–15mm，两件同高=构型而非
        # 物件所致），推着盖沿/上棱产生偏航矩。收近后垫面仍在盖沿(44.5)
        # 外 5.8mm，垂降不蹭件。
        appr = (op0[:2] + _offc) - d0 * (R0 + 0.012)
        # 先在悬停高度合爪再平移：实测垫底随合爪下摆 143mm（开 1.0345→
        # 合 0.8911），旧版边平移边合，垫底一路扫进皿/板沿高度带，钩住
        # 大件边缘拖行 100-230mm（dish100 HDF5 f50-140 拖行实锤）。
        # 官方 2F-85 口径：fj 0.82=全合、0.0=全开。推挡要在闭合爪下平移
        for _pc in range(40):
            G.stepc(wt, 0.82)
            tick()
        # 与抓取粗对准同款迭代：一轮 48 拍只收敛 ~90%，迭代 3 轮重瞄准；
        # 每轮测量前先静止泵 20 拍避免"臂滞后 wt"被当成误差反向修正（同
        # 抓取粗对准的过冲自激修法）
        for _ca in range(5):
            for _ in range(20):
                G.stepc(wt, 0.82)
                tick()
            fcp, gapp, _, _ = G.face_geom()
            zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
            # 粗对准 z 目标 push_z+10mm：细伺服 z 权限 ±25mm 非累积重建，
            # 旧 +60mm 留 35mm+ 缺口永远补不回（dish100 zmin 冻 0.9217）。
            wt_goal = wt + _np.array([appr[0] - fcp[0], appr[1] - fcp[1],
                                      (push_z + 0.010) - zb])
            if (abs(wt_goal[0] - wt[0]) < 0.005
                    and abs(wt_goal[1] - wt[1]) < 0.005
                    and abs(wt_goal[2] - wt[2]) < 0.005):
                break
            w0 = wt.copy()
            p1 = wt_goal.copy()
            p1[2] = max(w0[2], wt_goal[2])
            for kk in range(1, 49):
                wt[:] = w0 + (p1 - w0) * (kk / 48.0)
                G.stepc(wt, 0.82)
                tick()
            for kk in range(1, 49):
                wt[:] = p1 + (wt_goal - p1) * (kk / 48.0)
                G.stepc(wt, 0.82)
                tick()
        # 垫面滚转调平（推姿态版）：悬停位实测Δ≈0.0004（本来就平），滚转
        # 是运输段 q5 3.54→4.0 才长出来的——reservoir cad12b 推姿态双垫底
        # 0.8889/0.9057 差17mm≈35°，一垫棱着地推件→恒偏航矩侧滑（+y 43mm
        # 犁船）。按射线差绕推轴 d0 把修正旋前乘进 hold_quat，两段自纠。
        _z9a = _tip_zs()
        if _z9a[0] is not None and _z9a[1] is not None:
            _th9 = -_math.atan2(_z9a[1] - _z9a[0], 0.024)
            _z9b = [None, None]
            for _pass9 in range(2):
                _c9, _s9 = _math.cos(0.5 * _th9), _math.sin(0.5 * _th9)
                _x1, _y1, _z1, _w1 = (float(d0[0]) * _s9,
                                      float(d0[1]) * _s9, 0.0, _c9)
                _x2, _y2, _z2, _w2 = G.hold_quat
                G.hold_quat = _np.array([
                    _w1 * _x2 + _w2 * _x1 + _y1 * _z2 - _z1 * _y2,
                    _w1 * _y2 + _w2 * _y1 + _z1 * _x2 - _x1 * _z2,
                    _w1 * _z2 + _w2 * _z1 + _x1 * _y2 - _y1 * _x2,
                    _w1 * _w2 - _x1 * _x2 - _y1 * _y2 - _z1 * _z2])
                for _ in range(35):
                    G.stepc(wt, 0.82)
                    tick()
                _z9b = _tip_zs()
                if (_z9b[0] is not None and _z9b[1] is not None
                        and abs(_z9b[1] - _z9b[0])
                        >= abs(_z9a[1] - _z9a[0]) - 0.001):
                    _th9 = -2.0 * _th9
                else:
                    break
            print("[grasp] ROLLFIX Δ=%+.4f→%s" % (
                _z9a[1] - _z9a[0],
                "%+.4f" % (_z9b[1] - _z9b[0])
                if _z9b[0] is not None and _z9b[1] is not None else "n/a"),
                flush=True)
        else:
            print("[grasp] ROLLFIX 无指垫命中，跳过", flush=True)
        w1 = wt.copy()
        ex = ey = ez = 9.9
        for kk in range(160):
            fcc, _, _, _ = G.face_geom()
            ex = appr[0] - fcc[0]
            ey = appr[1] - fcc[1]
            ez = (push_z + 0.004) - min(G.pad_bottom_z("L"),
                                        G.pad_bottom_z("R"))
            # ±25mm 权限：推挡细伺服曾用 ±4mm，dish/wellplate 实测 z 缺口
            # 22-26mm 完全补不回（垫停在台面上方硬推空程）。
            wt[0] = w1[0] + float(_np.clip(ex * 0.5, -0.025, 0.025))
            wt[1] = w1[1] + float(_np.clip(ey * 0.5, -0.025, 0.025))
            wt[2] = w1[2] + float(_np.clip(ez * 0.5, -0.025, 0.025))
            G.stepc(wt, 0.82)
            tick()
            if (kk > 40 and abs(ex) < 0.002 and abs(ey) < 0.002
                    and abs(ez) < 0.002):
                break
        fcc, gapp, _, _ = G.face_geom()
        print("[grasp] STAGE push-prep iters=%d fc=%s gap=%.4f zmin=%.4f "
              "push_z=%.4f obj=%s" % (
                  kk, _np.round(fcc, 4), gapp,
                  min(G.pad_bottom_z("L"), G.pad_bottom_z("R")), push_z,
                  _np.round(G.obj_pose(path), 4)), flush=True)
        # 垫底真值：多列 tip-only 网格最小命中；δ=真值−FK 供 FK 平滑回退
        _fk_prep = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
        _z9p = _tip_zs()
        _z9pv = [v for v in _z9p if v is not None]
        _zb_prep = min(_z9pv) if _z9pv else None
        _dz_fk = (_zb_prep - _fk_prep) if _zb_prep is not None else None
        print("[grasp] PADZRAY min=%s fk=%.4f delta=%s" % (
            "%.4f" % _zb_prep if _zb_prep is not None else "n/a",
            _fk_prep,
            "%+.4f" % _dz_fk if _dz_fk is not None else "n/a"), flush=True)
        # 左垫横向中心实测：沿 d 从 fc 后方 60mm 打 13 列平行射线，取
        # "left_fingertip" 命中的 uo 均值=左垫中心相对 fc 的 w 偏移。固定
        # 12mm 假设在 dish cad12c 推姿态实测只有 ~+4mm（fore3：uo 0/+8
        # 命中左垫、−8 是右垫），过度平移 8mm → 反向偏航矩 → 件 +y 漂百 mm。
        _woff = 0.012
        _los = []
        for _uo in _np.arange(-0.024, 0.0241, 0.004):
            _rp, _rh = _ray(
                (fcc[0] - d0[0] * 0.060 - d0[1] * _uo,
                 fcc[1] - d0[1] * 0.060 + d0[0] * _uo,
                 push_z + 0.004),
                (float(d0[0]), float(d0[1]), 0.0), 0.25)
            if _rh is not None and _rp and "left_fingertip" in _rp:
                _los.append(float(_uo))
        if len(_los) >= 2:
            _woff = float(_np.clip(_np.mean(_los), -0.020, 0.020))
        print("[grasp] PUSH_WOFF left=%+.4f n=%d" % (_woff, len(_los)),
              flush=True)
        # 预对准收敛门：残差 >15mm 时绝不进推挡环（v6 dish 在偏离 80mm 的
        # 位姿上硬推，垫从错位方向碾过皿身把它掀出台面）
        prep_ok = (abs(appr[0] - fcc[0]) <= 0.015
                   and abs(appr[1] - fcc[1]) <= 0.015)
        if not prep_ok:
            print("[grasp] PUSH_PREP_SHORT ex=%.4f ey=%.4f" % (
                appr[0] - fcc[0], appr[1] - fcc[1]), flush=True)

        obj_start = G.obj_pose(path)
        _n0 = (float(_np.linalg.norm(
            _np.asarray(xyz[:2]) - _np.asarray(obj_start[:2])))
            if obj_start is not None else float("inf"))
        touched = False
        stall_n = 0
        hist = []
        dist = float("nan")
        dist_min = float("inf")
        n = 0
        d = d0.copy()
        # 驱动导轨：xy 目标累计位移按全程 0.45m 夹紧、z 累计下探 ≤25mm 且
        # 垫底不破台垫顶；旧版纯积分在物体被撞飞后一路追着加（v6 dish
        # wt 追到 −2.6、垫底 0.47，把皿犁到 z −685m）
        wt_x0, wt_y0, wt_z0 = float(wt[0]), float(wt[1]), float(wt[2])
        opc_prev = None
        _rel = False
        for n in range(900 if prep_ok else 0):
            opc = G.obj_pose(path)
            if opc is None:
                break
            gvec = _np.array([xyz[0] - opc[0], xyz[1] - opc[1]])
            dist = float(_np.linalg.norm(gvec))
            if dist < dist_min:
                dist_min = dist
            # 起射检测：正常推速 ≤2.5mm/拍，单拍 >6mm = 件被甩出（低摩擦
            # 台面上停不住），立即停手交给重试趟
            if (opc_prev is not None
                    and float(_np.linalg.norm(opc[:2] - opc_prev[:2]))
                    > 0.006):
                print("[grasp] PUSH_LAUNCH dist=%.4f jump=%.4f obj=%s" % (
                    dist, float(_np.linalg.norm(opc[:2] - opc_prev[:2])),
                    _np.round(opc, 4)), flush=True)
                _rel = True
                break
            # 越过目标后的回追=反向犁穿（wellplate 实测 0.048→0.274 越追
            # 越远）：贴近过（<20mm）又离开 6mm 以上，立即停手并撤压
            if dist_min < 0.020 and dist > dist_min + 0.006:
                print("[grasp] PUSH_CROSS dist=%.4f dist_min=%.4f" % (
                    dist, dist_min), flush=True)
                _rel = True
                break
            if dist < 0.0015:
                _rel = True
                break
            # 越靶平面硬停：沿初始推线 d0 的投影超过 入环距离+12mm → 已
            # 越过目标平面，再推只会越远。cad12c 侧滑飞越时 dist_min
            # 0.037–0.224 从未进 20mm 交叉门，件被一路犁到 240–450mm 外。
            if (obj_start is not None
                    and ((opc[0] - obj_start[0]) * float(d0[0])
                         + (opc[1] - obj_start[1]) * float(d0[1]))
                    > _n0 + 0.012):
                print("[grasp] PUSH_PLANE dist=%.4f proj=%.4f" % (
                    dist, (opc[0] - obj_start[0]) * float(d0[0])
                    + (opc[1] - obj_start[1]) * float(d0[1])), flush=True)
                _rel = True
                break
            d = gvec / max(dist, 1e-9)
            R = _support(d)
            fcc, _, _fu9, _fw9 = G.face_geom()
            # 取证（GRASP_FORENSICS=1）：合爪后 n=130 拍处从 fc 后方沿推方向
            # 射线量"垫前沿相对 fc 的真实前伸量"与皿/板壁面位置——零接触时
            # 用它区分"面心假设偏了"还是"垫根本不在此高度带"。
            if os.environ.get("GRASP_FORENSICS") and n == 130:
                _q3, _, _pw, _ = G.arm.state()
                print("[fore3] pushpose fc=%s wt=%s q0-5=%s d=%s gap=%.4f" % (
                    _np.round(fcc, 4), _np.round(wt, 4),
                    _np.round(_q3[:6], 3), _np.round(d, 3),
                    G.face_geom()[1]), flush=True)
                for _zr in (0.8790, 0.8850, 0.8910):
                    for _uo in (-0.008, 0.0, 0.008):
                        _o = _np.array([fcc[0] - d[0] * 0.060 - d[1] * _uo,
                                        fcc[1] - d[1] * 0.060 + d[0] * _uo,
                                        _zr])
                        _rp, _rh = _ray(_o, (d[0], d[1], 0.0), 0.25)
                        if _rh is None:
                            _txt = "  ---"
                        else:
                            _ax = float((_rh[0] - _o[0]) * d[0]
                                        + (_rh[1] - _o[1]) * d[1])
                            _txt = "  rel_fc=%+6.1fmm %s" % (
                                (_ax - 0.060) * 1e3, (_rp or "?")[-30:])
                        print("[fore3] z%.3f u%+.3f%s" % (_zr, _uo, _txt),
                              flush=True)
            # 接触面：垫块前沿 ≡ fc（合拢后双面共面）。预载必须给穿透量：
            # 旧式 R+0.0015 把面停在支撑面外侧 → 恒留 1.5mm 空气间隙，
            # 任何形状都永远不接触（dish/wellplate 两个物理时代零接触的
            # 构造性根源；旧式 R+0.0065 更是 6.5mm 空档——反过来也证明
            # 垫面相对 fc 前伸 <1.5mm）。改为压入 2mm：实际穿透 0.6–2mm。
            # 面线过几何中心（opc+offc）而非原点：圆件原点偏置时贴原点推
            # = 偏心矩 → 无形自旋 → 原点画圈 70–130mm，伺服追幻影犁穿
            # （dish100 v6 翻车的真因）。
            # 末段零预载 + 分级进给：贴 2mm 预载在越过目标后仍持续压件，
            # wellplate cad11y 停手后仍滑 39mm（6.7→45.8）。末段只留
            # 0.5mm 追踪间隙，近目标 ≤0.5mm/拍，越目标沿 −d 撤 12mm。
            _pre = (0.002 if dist > 0.030
                    else (0.0012 if dist > 0.012 else 0.0004))
            # 左垫过中心：官方爪全合时两指碰撞面纵向错位 ~11.5mm（fore3
            # wellplate 实测左指尖前脸 fc−1.5mm、右指尖 fc−13mm），实际
            # 推件的是 +w 侧左垫。把左垫中心对准物体几何中心，否则接触线
            # 偏 8–12mm=恒偏航矩。偏移量用 prep 期 PUSH_WOFF 实测值（固定
            # 12mm 在 dish 推姿态真值只有 ~4mm，反偏 8mm 同样侧甩）。
            fc_t = (opc[:2] + _offc) - _fw9[:2] * _woff - d * (R - _pre)
            # 全程缓速进给：垫带贴真值后无台面拖滞刹车，cad12c 2mm/拍
            # （120mm/s）在 μ≈0.003 台面上把件当传送带甩飞（reservoir/dist
            # 0.36→0.46、dish +y 百 mm，居中伺服权限=进给量全被吃掉）。
            # 上限 0.8mm/拍：一半权限留给横向居中，240mm≈300 拍<900。
            if dist > 0.030:
                _adv = 0.0008
            elif dist > 0.015:
                _adv = 0.0006
            elif dist > 0.006:
                _adv = 0.0004
            elif dist > 0.003:
                _adv = 0.0002
            else:
                _adv = 0.0001
            # 未接触前限速：接触瞬间垫速 2mm/拍=120mm/s，对 20–30g 轻
            # 质件是锤击（reservoir 首触即 launch 跳 6–15mm 甩出 150mm）
            if not touched:
                _adv = min(_adv, 0.0006)
            wt[0] += float(_np.clip(fc_t[0] - fcc[0], -_adv, _adv))
            wt[1] += float(_np.clip(fc_t[1] - fcc[1], -_adv, _adv))
            wt[0] = float(_np.clip(wt[0], wt_x0 - 0.05, wt_x0 + 0.45))
            wt[1] = float(_np.clip(wt[1], wt_y0 - 0.45, wt_y0 + 0.45))
            zb = min(G.pad_bottom_z("L"), G.pad_bottom_z("R"))
            # 垫底真值伺服：每 3 拍 w 向 8 列 tip-only 网格（_tip_zs），
            # 仅取 fingertip 命中——inner_finger 底面高 ~30mm 是假真值
            # （cad12b reservoir 误采 0.9225，伺服把垫压上船顶侧滑）。
            # 命中刷新 δ，无命中走 δ 锚定 FK 连续量（冻结上次读数会在
            # 射线被挡时无限下压）。
            if n % 3 == 0:
                _zs9 = [v for v in _tip_zs() if v is not None]
                if _zs9:
                    _dz_fk = min(_zs9) - zb
            zb = zb + _dz_fk if _dz_fk is not None else zb
            wt[2] += float(_np.clip(push_z - zb, -0.002, 0.002))
            wt[2] = min(wt[2], wt_z0 + 0.025)
            if zb < 0.8746:
                wt[2] += (0.8746 - zb)
            G.stepc(wt, 0.82)
            tick()
            # 物体丢失看门狗：掉出台面以下或单拍位移 >6cm（被碾飞/炸开）
            # → 立即停手，别让 900 拍样本全是爆飞轨迹
            if (opc[2] < 0.8000
                    or (opc_prev is not None
                        and float(_np.linalg.norm(opc[:2] - opc_prev[:2]))
                        > 0.060)):
                print("[grasp] PUSH_OBJ_LOST obj=%s" % _np.round(opc, 4),
                      flush=True)
                break
            opc_prev = opc.copy()
            if (obj_start is not None and not touched
                    and float(_np.linalg.norm(opc[:2] - obj_start[:2]))
                    > 0.0015):
                touched = True
            if not touched and n >= 300:
                print("[grasp] PUSH_NO_TOUCH n=%d fc=%s obj=%s" % (
                    n, _np.round(fcc, 4), _np.round(opc, 4)), flush=True)
                break
            if touched:
                hist.append(opc[:2].copy())
                if len(hist) > 40:
                    hist.pop(0)
                    if (float(_np.linalg.norm(hist[-1] - hist[0])) < 0.0003
                            and dist >= 0.0015):
                        stall_n += 1
                        if stall_n >= 5:
                            print("[grasp] PUSH_STALL dist=%.4f obj=%s" % (
                                dist, _np.round(opc, 4)), flush=True)
                            break
                    else:
                        stall_n = 0
            if n % 100 == 0:
                print("[grasp]   push %3d dist=%.4f fc=%s zb=%.4f obj=%s" % (
                    n, dist, _np.round(fcc, 4), zb, _np.round(opc, 4)),
                    flush=True)
        # 撤压：沿 −d 退 12mm 释放残压，再静置 30 拍测稳定落点——末段
        # 预载持续压件会让件绕垫角挤射（wellplate cad11y 停手后滑 39mm）
        if _rel:
            for _ in range(20):
                wt[0] -= float(d[0]) * 0.0006
                wt[1] -= float(d[1]) * 0.0006
                G.stepc(wt, 0.82)
                tick()
        for _ in range(30):
            G.stepc(wt, 0.82)
            tick()
        _opend = G.obj_pose(path)
        opf = _opend
        _fd = float("nan")
        if _opend is not None:
            _fd = float(_np.linalg.norm(
                _np.asarray(xyz[:2]) - _np.asarray(_opend[:2])))
        print("[grasp] STAGE push iters=%d dist=%.4f dist_min=%.4f "
              "final=%.4f touched=%s" % (
                  n, dist, dist_min, _fd, touched), flush=True)
        # 多趟回追：低摩擦台面上件越目标后会滑 40–340mm，停手一次到不了
        # 判据。没到位就重开一趟（入口重读活体位姿、重定推方向，自然从
        # 反向接近），最多 2 次重试。
        _try = int(P.get("_push_try", 0))
        # 0.026：xy_tol 0.03 件的达标即停门。cad12c wellplate 首趟
        # 0.0271（已在判据内）被旧 0.015 门重试，反向犁到 0.2286。
        _ok = float(P.get("push_ok", 0.026))
        if _np.isfinite(_fd) and _fd > _ok and _try < 2:
            P2 = dict(P)
            P2["_push_try"] = _try + 1
            print("[grasp] PUSH_RETRY try=%d final=%.4f" % (_try + 1, _fd),
                  flush=True)
            return _push_flow(mv, G, path, xyz, op0, P2, tick)

        # 撤离以实测腕位重建目标：压滞时 wt 积分会领先物理位，直接反推
        # 会让撤离变成继续前顶（先抬 40mm，再沿推反向退 60mm）。
        q, qd, pp, wq = G.arm.state()
        wt = pp.copy()
        for _ in range(40):
            wt[2] += 0.001
            G.stepc(wt, 0.82)
            tick()
        for _ in range(60):
            wt[0] -= float(d0[0]) * 0.001
            wt[1] -= float(d0[1]) * 0.001
            G.stepc(wt, 0.82)
            tick()
        try:
            import omni.usd
            from pxr import Usd, UsdGeom
            _st = omni.usd.get_context().get_stage()
            _pr = _st.GetPrimAtPath(path) if _st else None
            _w = (UsdGeom.XformCache(Usd.TimeCode.Default())
                  .GetLocalToWorldTransform(_pr).ExtractTranslation()
                  if _pr else None)
            print("[grasp] XCHK usd=%s physx=%s" % (
                _np.round(_np.asarray(_w), 4) if _w is not None else "n/a",
                _np.round(opf, 4)), flush=True)
        except Exception as _e:
            print("[grasp] XCHK skip:", _e, flush=True)
        print("[grasp] DONE %-20s fj_block=%.4f obj_final=%s dz_total=%+.4f" % (
            name, -1.0, _np.round(opf, 4), opf[2] - op0[2]), flush=True)
        return None

    E.Mover.arc_arm = _arc_arm_grasp
    print("[grasp] REC_ARM_GRASP 真抓取教师已挂载", flush=True)

sys.exit(E.main())
