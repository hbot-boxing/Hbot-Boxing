#!/usr/bin/env python3
"""03 阶段 BC：官方拳击数据集 + 出拳帧加权 + 保守微调。

与官方 `train_sl.py` 的三处差异，全部依据清单 §32 的数据自检结果：

1. **出拳帧加权**：腕前伸 >0.25 m 的帧权重线性升到 `1 + --punch-weight`。
   实测 >0.40 m 的出拳帧只占 4.31%，中位数仅 0.238 m；不加权会退化成抱架。
2. **小学习率**：默认 3e-5（官方 3e-4 的 1/10）。01 底座输出（lat 0.653 / up 0.553）
   已超官方标签 p99（0.511 / 0.419），大步长会把走路能力冲掉。
3. **选择性冻结**：`--freeze-prefix` 指定的参数名（默认 `prior.`）在前
   `--freeze-epochs` 个 epoch 冻结，之后解冻，用于保住 01 的走路时序分支。

用法：
    source scripts/train_env.sh
    $HB_PY tools/train_bc.py \\
        --data /mnt/hbotdata/tmp/amp_prepared/amp-data/prepared \\
        --init-checkpoint /mnt/hbotdata/tmp/sl_walk_v4_800ep/epoch_000800.pt \\
        --output /mnt/hbotdata/tmp/bc_v1 --epochs 800
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HOLOMOTION = "/mnt/hbotdata/tmp/HoloMotion"
DEFAULT_ASSETS = f"{HOLOMOTION}/thirdparties/HoloMotion_assets/holoboxing"
DEFAULT_LOWER = f"{HOLOMOTION}/models/holomotion-v2"

VELOCITY_WEIGHT = 20.0
MAX_FRAME_STEP_M = 0.15
PUNCH_FWD_LO = 0.25
PUNCH_FWD_HI = 0.45


def weighted_loss(prediction, target, statistics, punch_weight):
    """出拳帧加权版的 normalized_loss（velocity 项沿用官方跨帧定义）。"""
    pstd = statistics["position"]["std"].to(prediction)
    rstd = statistics["rotation225"]["std"].to(prediction)
    diff = (prediction - target).reshape(-1, 5, 5, 9)
    position = ((diff[..., :3] / pstd) ** 2).mean(dim=(1, 2, 3))
    rotation = ((diff[..., 3:] / rstd) ** 2).mean(dim=(1, 2, 3))

    pred_pos = prediction.reshape(-1, 5, 5, 9)[..., :3]
    targ_pos = target.reshape(-1, 5, 5, 9)[..., :3]
    pred_step = torch.clamp(pred_pos[:, 1:] - pred_pos[:, :-1], -MAX_FRAME_STEP_M, MAX_FRAME_STEP_M)
    targ_step = torch.clamp(targ_pos[:, 1:] - targ_pos[:, :-1], -MAX_FRAME_STEP_M, MAX_FRAME_STEP_M)
    velocity = (((pred_step - targ_step) / pstd[1:]) ** 2).mean()

    peak = torch.maximum(targ_pos[:, 0, 1, 0], targ_pos[:, 0, 2, 0])
    ramp = ((peak - PUNCH_FWD_LO) / (PUNCH_FWD_HI - PUNCH_FWD_LO)).clamp(0.0, 1.0)
    weight = 1.0 + punch_weight * ramp

    pos_w = (weight * position).sum() / weight.sum()
    rot_w = (weight * rotation).sum() / weight.sum()
    total = 0.5 * pos_w + 0.5 * rot_w + VELOCITY_WEIGHT * velocity
    return total, {
        "position_loss": pos_w.detach(),
        "rotation_loss": rot_w.detach(),
        "velocity_loss": velocity.detach(),
        "punch_fraction": (peak > 0.40).float().mean().detach(),
        "mean_weight": weight.mean().detach(),
    }


def set_freeze(actor, prefix, frozen):
    n = 0
    for name, param in actor.named_parameters():
        if name.startswith(prefix):
            param.requires_grad = not frozen
            n += 1
    return n


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="含 manifest.json 的 prepared 目录")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init-checkpoint", type=Path, help="01 阶段 SL 产物，用作 BC 初始化")
    p.add_argument("--config", type=Path)
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-5)
    p.add_argument("--punch-weight", type=float, default=3.0)
    p.add_argument("--freeze-prefix", default="prior.")
    p.add_argument("--freeze-epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--smoke", action="store_true", help="只跑 1 个 batch 后退出，不保存模型")
    p.add_argument("--assets", default=os.environ.get("HOLOBOXING_ASSETS", DEFAULT_ASSETS))
    p.add_argument("--lower", default=os.environ.get("HOLOBOXING_LOWER", DEFAULT_LOWER))
    return p.parse_args()


def main():
    args = parse()
    from holoboxing.data.contract import ROBOT_KINEMATICS
    from holoboxing.training.resources import load_neutral_reference, resolve_resources
    from holoboxing.training.rsl_rl.modules.actor_critic import JointActor
    from holoboxing.training.supervised.data import Records
    from holoboxing.training.supervised.statistics import fit_statistics, physical_metrics
    from holoboxing.training.supervised.training import load_supervised, save_checkpoint
    from holoboxing.training.tasks.combat.config.sandbag import TrainConfig

    if args.init_checkpoint is not None and args.config is None:
        saved_cfg = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False).get("config")
        config = TrainConfig(**saved_cfg) if saved_cfg else TrainConfig()
    else:
        config = TrainConfig(**json.loads(args.config.read_text())) if args.config else TrainConfig()
    tree, paths, _ = resolve_resources(args.assets, args.lower)
    records = Records(args.data / "manifest.json")
    validation = Records(args.data / "manifest.json", split="validation", allow_empty=True)
    if records.manifest["asset_identity"].get("robot_kinematics") != ROBOT_KINEMATICS:
        raise ValueError("数据集与当前 XML 运动学不一致")
    if records.manifest["asset_identity"]["resource_manifest_sha256"] != tree.manifest_sha256:
        raise ValueError("数据集与训练资源不一致")

    statistics, normalizer = fit_statistics(records)
    reference = load_neutral_reference(paths["lower_onnx"], paths["arena_scene"])
    if args.init_checkpoint is None:
        actor = JointActor(reference, config).to(args.device)
    else:
        actor, _, _ = load_supervised(args.init_checkpoint, config, reference, args.device)
    normalizer = normalizer.to(args.device).eval().requires_grad_(False)
    loss_stat = {
        k: {**statistics[k], "std": statistics[k]["std"].to(args.device)}
        for k in ("position", "rotation225")
    }

    if args.smoke:
        actor.train()
        batch = next(iter(records.batches(args.batch_size, seed=args.seed, device=args.device)))
        n_frozen = set_freeze(actor, args.freeze_prefix, True)
        prediction = actor(normalizer(batch))
        loss, parts = weighted_loss(prediction, batch["target_pose"], loss_stat, args.punch_weight)
        loss.backward()
        print(json.dumps({
            "smoke_ok": True, "frozen_groups": n_frozen,
            "trainable_params": sum(p.requires_grad for p in actor.parameters()),
            "pred_shape": list(prediction.shape),
            "loss": round(float(loss.detach()), 6),
            **{k: round(float(v), 6) for k, v in parts.items()},
        }), flush=True)
        return

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.Adam((p for p in actor.parameters()), lr=args.learning_rate)
    log = (args.output / "metrics.jsonl").open("a")
    steps = 0
    print(json.dumps({
        "lr": args.learning_rate, "punch_weight": args.punch_weight,
        "freeze_prefix": args.freeze_prefix, "freeze_epochs": args.freeze_epochs,
        "train_samples": records.sample_count(), "val_samples": validation.sample_count(),
    }), flush=True)

    for epoch in range(args.epochs):
        if args.freeze_epochs > 0:
            n_frozen = set_freeze(actor, args.freeze_prefix, epoch < args.freeze_epochs)
            if epoch == 0:
                print(f"[freeze] {args.freeze_prefix} -> {n_frozen} 组参数", flush=True)
        actor.train()
        sums, seen = {}, 0
        started = time.monotonic()
        for batch in records.batches(args.batch_size, seed=args.seed + epoch, device=args.device):
            prediction = actor(normalizer(batch))
            loss, parts = weighted_loss(prediction, batch["target_pose"], loss_stat, args.punch_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            metrics = {**parts, **physical_metrics(prediction.detach(), batch)}
            size = len(batch["self"])
            seen += size
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + float(v) * size

        actor.eval()
        vsums, vseen = {}, 0
        with torch.no_grad():
            for batch in validation.batches(args.batch_size, device=args.device):
                prediction = actor(normalizer(batch))
                _, parts = weighted_loss(prediction, batch["target_pose"], loss_stat, args.punch_weight)
                metrics = {**parts, **physical_metrics(prediction, batch)}
                size = len(batch["self"])
                vseen += size
                for k, v in metrics.items():
                    vsums[k] = vsums.get(k, 0.0) + float(v) * size

        row = {
            "epoch": epoch + 1, "step": steps,
            "train": {k: v / seen for k, v in sums.items()},
            "val": {k: v / vseen for k, v in vsums.items()} if vseen else {},
            "elapsed_s": round(time.monotonic() - started, 1),
        }
        log.write(json.dumps({k: (v if not isinstance(v, dict) else {a: round(float(b), 6) for a, b in v.items()}) for k, v in row.items()}) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            cursor = {"epoch": epoch + 1, "batch": 0, "seen": 0, "sums": {}}
            for target in (f"epoch_{epoch+1:06d}.pt", "last.pt"):
                save_checkpoint(
                    args.output / target, actor=actor, normalizer=normalizer,
                    config=config, statistics=statistics, records=records,
                    epoch=epoch + 1, step=steps, seed=args.seed,
                    learning_rate=args.learning_rate, batch_size=args.batch_size,
                    max_grad_norm=1.0, optimizer=optimizer, cursor=cursor,
                )
    log.close()
    print(f"[done] {args.output}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
