# -*- coding: utf-8 -*-
"""VLA 策略接入模板（未跟踪）：把任意训练好的 VLA 包装成与
outputs/eval_policy_loop.py 兼容的 HTTP /act 服务，harness 零改动。

协议（与 policy_server_retrieval.py 完全一致，stdlib 实现）：
  请求 JSON：
    {"task_id", "instruction", "instruction_en",
     "images": {"primary": {"shape": [H,W,3], "data": b64(zlib(rgb))},
                "wrist1":  {...}},
     "joints": [12 floats], "gripper": float(rad), "frame": int, "chunk": int}
  响应 JSON：
    {"actions": [[6 关节位置目标 rad + 夹爪目标 rad] × n], "done": bool}

动作契约：与演示 actions_joint 同语义（关节位置目标，夹爪 0.82≈闭合），
所以 SF/ROCKET 微调出的模型（无论动作头是 EE-delta 还是关节空间）只要在
后端适配层转成这套 7 维关节目标即可。

后端接入（--backend）：
  stub   —— 恒定零动作，仅验证 HTTP 链路，无需模型/权重。
  torch  —— python -c 动态导入：--model-module mypkg.mymod:build，
            build(ckpt_path, device) 返回对象，需实现
              act(obs) -> list[[7], ...]
            obs = {"images": {"primary": HxWx3 uint8 RGB, "wrist1": ...},
                   "instruction": str, "instruction_en": str,
                   "joints": np.ndarray[12], "gripper": float,
                   "frame": int, "chunk": int}
            图像预处理工具 letterbox_resize / imagenet_norm 供骨干按需调用。

用法：
  python outputs/vla_policy_server.py --port 8766 [--backend torch \
      --ckpt path.pt --model-module mypkg.mymod:build --device cuda]
"""
import argparse
import base64
import importlib
import json
import sys
import threading
import zlib

import numpy as np

ACTION_DIM = 7


def decode_image(img):
    a = np.frombuffer(zlib.decompress(base64.b64decode(img["data"])), dtype=np.uint8)
    return a.reshape(img["shape"])


def letterbox_resize(rgb, size):
    """等比缩放 + 居中黑边到 size×size（cv2 缺失时的最近邻实现）。"""
    h, w = rgb.shape[:2]
    s = min(size / float(h), size / float(w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    ys = (np.arange(nh) / s).astype(np.int32).clip(0, h - 1)
    xs = (np.arange(nw) / s).astype(np.int32).clip(0, w - 1)
    small = rgb[ys][:, xs]
    out = np.zeros((size, size, 3), dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def imagenet_norm(rgb):
    x = rgb.astype(np.float32) / 255.0
    return (x - np.array([0.485, 0.456, 0.406], np.float32)) / \
        np.array([0.229, 0.224, 0.225], np.float32)


class StubBackend:
    """恒定零动作：只验证协议链路。"""

    def act(self, obs):
        n = int(obs.get("chunk", 1))
        return [[0.0] * ACTION_DIM for _ in range(n)]


class TorchBackend:
    def __init__(self, ckpt, model_module, device):
        mod_name, _, attr = model_module.partition(":")
        if not attr:
            raise SystemExit("--model-module 需形如 mypkg.mymod:build")
        self.build = getattr(importlib.import_module(mod_name), attr)
        self.policy = self.build(ckpt, device)

    def act(self, obs):
        acts = self.policy.act(obs)
        out = []
        for a in np.asarray(acts, dtype=np.float64).reshape(-1, ACTION_DIM):
            out.append([float(v) for v in a])
        return out


STATE = {"backend": None, "lock": threading.Lock()}


def _make_handler():
    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        server_version = "VLAPolicy/0.1"

        def log_message(self, fmt, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                self._send(200, {"ok": True,
                                 "backend": type(STATE["backend"]).__name__})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/act"):
                self._send(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            obs = {
                "task_id": req.get("task_id", ""),
                "instruction": req.get("instruction", ""),
                "instruction_en": req.get("instruction_en", ""),
                "images": {k: decode_image(v)
                           for k, v in (req.get("images") or {}).items()},
                "joints": np.asarray(req.get("joints") or [], dtype=np.float64),
                "gripper": float(req.get("gripper", 0.0)),
                "frame": int(req.get("frame", 0)),
                "chunk": int(req.get("chunk", 8)),
            }
            with STATE["lock"]:
                try:
                    acts = STATE["backend"].act(obs)
                except Exception as e:  # 后端异常回 500，harness 会按失败记录
                    self._send(500, {"error": repr(e)})
                    return
            self._send(200, {"actions": acts, "done": False})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backend", choices=["stub", "torch"], default="stub")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--model-module", default="")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.backend == "torch":
        if not a.ckpt or not a.model_module:
            raise SystemExit("torch 后端需要 --ckpt 与 --model-module")
        STATE["backend"] = TorchBackend(a.ckpt, a.model_module, a.device)
    else:
        STATE["backend"] = StubBackend()

    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer((a.host, a.port), _make_handler())
    print("VLA 策略服务：http://%s:%d  backend=%s"
          % (a.host, a.port, type(STATE["backend"]).__name__), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
