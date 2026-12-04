"""循环自动演示：机械臂反复 抓取-搬运-放下 + 夹爪开合 + 离心机盖开合。GUI 常驻循环。"""
import os
import sys
import time
import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({"headless": False, "width": 1280, "height": 720})
import omni.usd
import omni.timeline
from pxr import UsdGeom

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ctx = omni.usd.get_context()
assert ctx.open_stage(os.path.join(PROJ, "assets", "scenes", "biolab_main_v10.usda"))
stage = ctx.get_stage()

# 抬 GPU 接触容量（与 eval --gpu-cap 同），否则默认容量丢碰撞、报 aggregate pairs 错。
from pxr import PhysxSchema
for q in stage.Traverse():
    if q.GetTypeName() == "PhysicsScene":
        api = PhysxSchema.PhysxSceneAPI.Apply(q)
        api.CreateGpuTotalAggregatePairsCapacityAttr(16384)
        api.CreateGpuFoundLostAggregatePairsCapacityAttr(16384)
        api.CreateGpuCollisionStackSizeAttr(536870912)

# 钳制 per-body 求解迭代：TGS 场景下 velocity>4 会告警，统一降到 4。
for q in stage.Traverse():
    for nm in ("physics:solverVelocityIterations", "physics:solverPositionIterations"):
        a = q.GetAttribute(nm)
        if a and a.IsValid() and a.Get() is not None and a.Get() > 4:
            a.Set(4)

tl = omni.timeline.get_timeline_interface()
# 补时间范围，消除 "no usable time-code range" 警告（单帧循环会妨碍时间累积传感器）。
stage.SetStartTimeCode(0)
stage.SetEndTimeCode(1000000)
tl.play()
for _ in range(30):
    app.update()

from _robot_ik import ArmFollower
arm = ArmFollower("/World/Robot/Robot1Mount/ur5e")

OBJ = "/World/TaskArea/Stations/WellPlate96"
START = np.array([-1.579, -0.79, 0.8823])
TARGET = np.array([-1.5793, -0.6772, 0.8838])
LID = "/World/TaskArea/Equipment/Centrifuge/Joints/LidJoint"
lid_attr = stage.GetPrimAtPath(LID).GetAttribute("drive:angular:physics:targetPosition")
obj_prim = stage.GetPrimAtPath(OBJ)
kin = obj_prim.GetAttribute("physics:kinematicEnabled")

# 全部可动仪器关节：(path, 'a'角/'l'线, 打开值)。每轮扫一遍，让所有仪器都动。
JOINTS = [
    ("/World/TaskArea/Equipment/Centrifuge/Joints/LidJoint", 'a', -90),
    ("/World/TaskArea/Equipment/Centrifuge/Joints/RotorJoint", 'a', 360),
    ("/World/TaskArea/Equipment/Pipette/Joints/pipette_button", 'l', -0.008),
    ("/World/TaskArea/Equipment/Pipette/Joints/pipette_ejector", 'l', -0.0095),
    ("/World/TaskArea/Equipment/Pipette/Joints/knob", 'a', 80),
    ("/World/TaskArea/Stations/AClass/Co2Incubator/Joints/door", 'a', -90),
    ("/World/TaskArea/Stations/AClass/Co2Incubator/Joints/gas_knob", 'a', 85),
    ("/World/TaskArea/Stations/AClass/BiosafetyCabinet/Joints/sash", 'l', 0.16),
    ("/World/TaskArea/Stations/AClass/CellCounter/Joints/tray", 'l', -0.11),
    ("/World/TaskArea/Stations/AClass/CellCounter/Joints/cnt_lid", 'a', -90),
    ("/World/TaskArea/Stations/AClass/CryoBox25/Joints/cryo_lid", 'l', -0.1),
    ("/World/TaskArea/Stations/AClass/LN2Dewar/Joints/dewar_lid", 'a', 110),
    ("/World/TaskArea/Stations/CentriMini/joints/lid", 'a', 90),
    ("/World/TaskArea/Stations/CentriMini/joints/rotor", 'a', 360),
    ("/World/TaskArea/Stations/ThermalCycler/joints/lid", 'a', -100),
    ("/World/TaskArea/Stations/ThermalCycler/joints/lid_lever", 'a', -50),
    ("/World/TaskArea/Stations/VortexGenie2/joints/switch", 'a', 20),
    ("/World/TaskArea/Stations/VortexGenie2/joints/knob", 'a', 200),
]
_jattr = {}
for p, k, v in JOINTS:
    pr = stage.GetPrimAtPath(p)
    if pr:
        _jattr[p] = pr.GetAttribute(
            "drive:%s:physics:targetPosition" % ("angular" if k == 'a' else "linear"))


def setj(p, val):
    a = _jattr.get(p)
    if a and a.IsValid():
        a.Set(float(val))


def place(p, xyz):
    from pxr import Gf
    xf = UsdGeom.Xformable(p)
    op = xf.GetTranslateOp()
    if op:
        op.Set(Gf.Vec3d(*[float(v) for v in xyz]))


def wait(n):
    for _ in range(n):
        app.update()


def lid_to(deg, n=40):
    if lid_attr and lid_attr.IsValid():
        lid_attr.Set(float(deg))
    wait(n)


cycle = 0
while True:
    cycle += 1
    print(f"=== cycle {cycle} ===", flush=True)
    # reset
    kin.Set(True)
    place(obj_prim, START)
    arm.reset()
    wait(10)
    # approach
    grasp = START + np.array([0, 0, 0.14])
    w0 = arm.state()[2]
    for i in range(1, 13):
        t = i / 12.0
        arm.step(w0 + (grasp - w0) * t, 0.0)
        app.update()
    for _ in range(5):
        arm.step(grasp, 0.9)
        app.update()
    w = arm.state()[2]
    off = START - w
    # carry
    end = TARGET + np.array([0, 0, 0.14])
    top0 = grasp + np.array([0, 0, 0.06])
    top1 = end + np.array([0, 0, 0.06])
    for a, b in [(grasp, top0), (top0, top1), (top1, end)]:
        for i in range(1, 15):
            t = i / 14.0
            arm.step(a + (b - a) * t, 0.9)
            app.update()
            w = arm.state()[2]
            place(obj_prim, w + off)
    # release
    place(obj_prim, TARGET)
    for _ in range(4):
        arm.step(end, 0.0)
        app.update()
    kin.Set(False)
    wait(20)
    # 扫一遍所有仪器：开→合，让每台都动
    for p, k, v in JOINTS:
        setj(p, v)
        wait(15)
        setj(p, 0)
        wait(8)
    # retract arm home
    arm.reset()
    wait(10)
