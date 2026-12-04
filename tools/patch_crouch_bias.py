#!/usr/bin/env python3
"""EXP-33：给策略 ONNX 输出加固定「半蹲」姿态偏置（只平移，不改权重）。

输出 target_pose 形状 [1, 225] = 5 帧 × 5 点 × 9（点序：骨盆、左腕、右腕、左踝、右踝）。
偏置只改各点的 z（位置第 3 维），旋转 6 维不动：
    骨盆 z += pelvis（默认 -0.06）
    双腕/双踝 z += keep（默认 +0.06）
即「骨盆下压、踝保持世界高度、双腕也保持原高度」——EXP-27 证明这是能蹲住的写法。

用法：
    $HB_PY tools/patch_crouch_bias.py src.onnx dst.onnx --pelvis -0.06 --keep 0.06
"""

import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_bias(pelvis: float, keep: float) -> np.ndarray:
    bias = np.zeros((1, 225), np.float32)
    for f in range(5):
        base = f * 45
        bias[0, base + 0 * 9 + 2] += pelvis
        for point in (1, 2, 3, 4):
            bias[0, base + point * 9 + 2] += keep
    return bias


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--pelvis", type=float, default=-0.06)
    ap.add_argument("--keep", type=float, default=0.06)
    args = ap.parse_args()

    model = onnx.load(args.src)
    graph = model.graph
    out = graph.output[0]
    orig = out.name
    raw = orig + "_raw"

    # 校验器按名字取 target_pose，所以最终输出名必须保持原样：
    # 把原生产节点的输出改名为 raw，再让 Add 节点用原名输出。
    for node in graph.node:
        for i, name in enumerate(node.output):
            if name == orig:
                node.output[i] = raw
        for i, name in enumerate(node.input):
            if name == orig:
                node.input[i] = raw

    graph.initializer.append(
        numpy_helper.from_array(build_bias(args.pelvis, args.keep), name="crouch_bias")
    )
    graph.node.append(
        helper.make_node("Add", [raw, "crouch_bias"], [orig], name="crouch_add")
    )
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, args.dst)
    print(f"{args.dst}: pelvis {args.pelvis:+.3f} m, wrists/ankles {args.keep:+.3f} m, output {orig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
