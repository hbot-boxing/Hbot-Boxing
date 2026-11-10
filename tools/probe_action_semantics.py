#!/usr/bin/env python3
"""03 阶段前置探针：查明 225 维动作的物理语义。

回答三个问题：
1. env 自带的 standing_reference 是什么形状、是不是 225 维默认姿态
2. 5 个槽（5x5x9 的第一维）分别对应身体哪个部位
3. 给某个槽加 +x 偏移后，哪个 link 会移动

用法：
    source scripts/train_env.sh && $HB_PY tools/probe_action_semantics.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from check_route_01_02 import build_env, setup_scene, _setup_import_paths  # noqa: E402


def link_positions(env):
    import torch

    x = env.physics.data.xpos
    arr = x.numpy() if hasattr(x, "numpy") else __import__("numpy").asarray(x)
    t = torch.as_tensor(arr).cpu()
    return t[0] if t.dim() == 3 else t


def main():
    import torch

    _setup_import_paths()
    env = build_env()
    setup_scene(env, warmup=5)

    print("\n[0] env 上与 reference 相关的属性：")
    for name in dir(env):
        if "refer" in name.lower() or "standing" in name.lower():
            print(f"    {name} = {getattr(env, name)}")

    model = env.physics.model
    names = getattr(model, "body_names", None)
    print(f"\n[1] body 数量 {getattr(model, 'nbody', '?')}，前 30 个名字：")
    if names is not None:
        for i, n in enumerate(list(names)[:30]):
            print(f"    [{i:2d}] {n}")

    # 记录基准姿态下的所有 link 位置
    base = link_positions(env)
    print(f"\n[2] link 数量 {base.shape[0]}，前 10 个位置：")
    for i in range(min(10, base.shape[0])):
        p = base[i]
        print(f"    link[{i:2d}] ({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})")

    # 逐 link 槽加 +x 偏移，看各端点相对骨盆的位置变化（消除整体移动/倒地的干扰）
    ends = {"pelvis": 1, "L_hand": 29, "R_hand": 37, "L_foot": 7, "R_foot": 13}

    def rel():
        p = link_positions(env)
        return {k: p[i] - p[1] for k, i in ends.items()}

    zero = torch.zeros(1, 225, device=env.device)
    setup_scene(env, warmup=5)
    base_rel = rel()
    print("\n[3] 每个 link 槽 +x 0.20 m 后，各端点相对骨盆的位置变化（3 步，单位 m）：")
    print("    槽  " + "  ".join(f"{k:>8s}" for k in ends))
    for slot in range(5):
        setup_scene(env, warmup=5)
        act = torch.zeros(1, 5, 5, 9, device=env.device)
        act[:, slot, :, 0] = 0.20
        flat = act.reshape(1, 225)
        for _ in range(3):
            env.step({"robot_A": flat, "robot_B": zero})
        now = rel()
        row = "  ".join(f"{(now[k] - base_rel[k]).norm().item():8.3f}" for k in ends)
        print(f"     {slot}  {row}")
    env.close() if hasattr(env, "close") else None


if __name__ == "__main__":
    main()
