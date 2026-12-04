#!/usr/bin/env python3
"""B' 蒸馏：把 atk11 冻结策略的动作示范蒸馏进 sl_c 架构，带左右镜像增强。

监督目标在 225 维动作空间：sl_c 的 latent_policy(1095→32) 经冻结 decoder(32→225) 输出，
损失与 atk11 示范动作比较，梯度穿过冻结 decoder 回到 latent_policy（decoder 参数不动）。
数据每条按 50% 概率做左右镜像（obs 与 action 同一条规则），用来抵消 atk11 的单手偏科。

用法：
    source scripts/train_env.sh
    $HB_PY tools/bprime_distill.py --smoke                       # 20 步冒烟，只验证能跑通
    $HB_PY tools/bprime_distill.py --epochs 200 --output /mnt/hbotdata/tmp/bprime-distill
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

HOLOMOTION = "/mnt/hbotdata/tmp/HoloMotion"
DEFAULT_ASSETS = f"{HOLOMOTION}/thirdparties/HoloMotion_assets/holoboxing"
DEFAULT_LOWER = f"{HOLOMOTION}/models/holomotion-v2"
DEFAULT_INIT = "/mnt/hbotdata/tmp/boxing-sl-full200/epoch_000200.pt"
DEFAULT_DATASET = "/mnt/hbotdata/tmp/bprime-atk11/dataset.hdf5"
RL_FORMAT = "holoboxing_frozen_sphere32_rl_v1"

if HOLOMOTION not in sys.path:
    sys.path.insert(0, HOLOMOTION)

from holoboxing.training.rsl_rl.modules.normalization import (  # noqa: E402
    ActorNormalizer,
    unpack_actor_observations,
)
from holoboxing.training.spherical_actor import actor_from_state  # noqa: E402
from holoboxing.training.supervised.statistics import normalized_loss  # noqa: E402
from holoboxing.training.tasks.combat.config.sandbag import TrainConfig  # noqa: E402

from tools.mirror_obs_action import mirror_action, mirror_obs  # noqa: E402


def load_init(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = TrainConfig(**saved["config"])
    actor = actor_from_state(saved["actor"], saved["policy_spec"], config)
    normalizer = ActorNormalizer(until=int(saved["normalizer"]["until"]))
    normalizer.load_state_dict(saved["normalizer"], strict=True)
    if int(normalizer.count) <= 0:
        raise ValueError("初始 checkpoint 的观测归一化统计未拟合")
    return actor.to(device), normalizer.to(device).eval().requires_grad_(False), saved, config


def load_dataset(path, val_envs):
    import h5py

    with h5py.File(path, "r") as handle:
        obs = torch.from_numpy(handle["obs"][:])
        action = torch.from_numpy(handle["action"][:])
    env = (torch.arange(obs.shape[0]) // 2) % val_envs["num_envs"]
    validation = env >= val_envs["num_envs"] - val_envs["count"]
    return obs, action, validation


def batch_loss(actor, normalizer, obs, action, statistics, mirror_ratio):
    if mirror_ratio > 0:
        flip = torch.rand(obs.shape[0], 1, device=obs.device) < mirror_ratio
        obs = torch.where(flip, mirror_obs(obs), obs)
        action = torch.where(flip, mirror_action(action), action)
    current, task, history = unpack_actor_observations(obs)
    prediction = actor(normalizer({"self": current, "task": task, "history": history}))
    return normalized_loss(prediction, action, statistics), prediction


@torch.no_grad()
def evaluate(actor, normalizer, obs, action, statistics, device):
    losses, count, position, rotation = {}, 0, 0.0, 0.0
    for start in range(0, obs.shape[0], 4096):
        piece = slice(start, start + 4096)
        piece_obs, piece_action = obs[piece].to(device), action[piece].to(device)
        losses_piece, prediction = batch_loss(
            actor, normalizer, piece_obs, piece_action, statistics, 0.0
        )
        size = piece_obs.shape[0]
        for key, value in losses_piece.items():
            losses[key] = losses.get(key, 0.0) + float(value) * size
        points_pred = prediction.reshape(-1, 5, 5, 9)
        points_true = piece_action.reshape(-1, 5, 5, 9)
        position += float((points_pred[..., :3] - points_true[..., :3]).norm(dim=-1).mean()) * size
        rotation += float(
            torch.acos(
                (
                    (points_pred[..., 3:6] * points_true[..., 3:6]).sum(-1)
                    + (points_pred[..., 6:9] * points_true[..., 6:9]).sum(-1)
                ).div(2).clamp(-1, 1)
            ).mean()
        ) * size
        count += size
    return {
        **{key: value / count for key, value in losses.items()},
        "position_m": position / count,
        "rotation_deg": rotation / count * 57.29577951308232,
    }


def save_checkpoint(path, actor, normalizer, config, identity, epoch, metrics):
    actor.check_frozen()
    state = {
        f"taskpolicy_ego.{k}": v.detach().cpu().clone()
        for k, v in actor.state_dict().items()
    }
    # 对手侧与自家同构；动作映射校验要求两个角色的映射缓冲都存在。
    state.update(
        {key.replace("taskpolicy_ego.", "taskpolicy_opponent."): value.clone()
         for key, value in state.items()}
    )
    payload = {
        "format": RL_FORMAT,
        "config": asdict(config),
        "policy": state,
        "normalizers": {
            f"actor_ego.{k}": v.detach().cpu().clone()
            for k, v in normalizer.state_dict().items()
        },
        "policy_spec": actor.spec,
        "iteration": epoch,
        "identity": identity,
        "distillation": metrics,
    }
    torch.save(payload, path)


def check_rl_compatible(path, config, identity):
    """按 train_rl --policy-checkpoint 的检查项复核产物。"""
    from dataclasses import replace

    from holoboxing.training.spherical_rl import SphericalActorCritic

    # train_mujoco 在未指定 --config 时把 horizon_rho 置 0（32 维 latent 不适用该噪声）。
    config = replace(config, horizon_rho=0)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["format"] == RL_FORMAT, saved["format"]
    assert saved["identity"]["resources"] == identity["resources"]
    actor_state = {
        k.removeprefix("taskpolicy_ego."): v
        for k, v in saved["policy"].items()
        if k.startswith("taskpolicy_ego.")
    }
    actor = actor_from_state(actor_state, saved["policy_spec"], config)
    policy = SphericalActorCritic(actor, config)
    policy.validate_action_mapping(saved["policy"])
    stats = {
        k.removeprefix("actor_ego."): v
        for k, v in saved["normalizers"].items()
        if k.startswith("actor_ego.")
    }
    for role in ("ego", "opponent"):
        getattr(policy, f"taskpolicy_{role}").load_state_dict(actor_state, strict=True)
    ActorNormalizer(until=int(stats["until"])).load_state_dict(stats, strict=True)
    assert int(stats["count"]) > 0
    print("RL 兼容性复核：PASS（format / identity / policy_spec / 动作映射 / 归一化）")


def main():
    parser = argparse.ArgumentParser(description="B' atk11 动作蒸馏（镜像增强）")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--init", default=DEFAULT_INIT)
    parser.add_argument("--output", default="/mnt/hbotdata/tmp/bprime-distill")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mirror-ratio", type=float, default=0.5, help="每条样本被镜像的概率")
    parser.add_argument("--val-envs", type=int, default=6, help="留作验证的环境数（按 env 划分，避免同轨迹泄漏）")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--assets", default=DEFAULT_ASSETS)
    parser.add_argument("--lower", default=DEFAULT_LOWER)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--smoke", action="store_true", help="只跑 20 步，验证能跑通并复核产物")
    args = parser.parse_args()

    from holoboxing.training.resources import resolve_resources

    device = torch.device(args.device)
    _, _, resources = resolve_resources(Path(args.assets), Path(args.lower))
    identity = {"resources": {k: v["sha256"] for k, v in resources.items()}}

    actor, normalizer, saved_init, config = load_init(args.init, device)
    statistics = saved_init["loss_statistics"]
    obs, action, validation = load_dataset(
        args.dataset, {"num_envs": args.num_envs, "count": args.val_envs}
    )
    train_obs, train_action = obs[~validation], action[~validation]
    val_obs, val_action = obs[validation], action[validation]
    print(
        "数据：训练 %d 行 / 验证 %d 行；每条按 %.0f%% 概率镜像"
        % (train_obs.shape[0], val_obs.shape[0], args.mirror_ratio * 100)
    )

    parameters = list(actor.latent_policy.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "metrics.jsonl"

    steps = 20 if args.smoke else args.epochs * (
        (train_obs.shape[0] + args.batch - 1) // args.batch
    )
    done, best, started = 0, float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        actor.train()
        order = torch.randperm(train_obs.shape[0], generator=generator)
        sums, seen = {}, 0
        for start in range(0, train_obs.shape[0], args.batch):
            index = order[start : start + args.batch]
            piece_obs = train_obs[index].to(device)
            piece_action = train_action[index].to(device)
            losses, _ = batch_loss(
                actor, normalizer, piece_obs, piece_action, statistics,
                args.mirror_ratio,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            size = piece_obs.shape[0]
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.0) + float(value) * size
            seen += size
            done += 1
            if done % 200 == 0 or args.smoke:
                print(
                    "第 %d 轮 %d/%d 步  loss %.5f  用时 %.0fs"
                    % (epoch, start // args.batch + 1,
                       (train_obs.shape[0] + args.batch - 1) // args.batch,
                       sums["loss"] / seen, time.time() - started),
                    flush=True,
                )
            if done >= steps:
                break
        report = {"epoch": epoch, "step": done,
                  "train": {key: value / seen for key, value in sums.items()}}
        actor.eval()
        report["validation"] = evaluate(
            actor, normalizer, val_obs, val_action, statistics, device
        )
        print(json.dumps(report, allow_nan=False), flush=True)
        with log_path.open("a") as stream:
            stream.write(json.dumps(report, allow_nan=False) + "\n")
        if report["validation"]["loss"] < best:
            best = report["validation"]["loss"]
            save_checkpoint(output / "best.pt", actor, normalizer, config, identity, epoch, report)
        if epoch % args.save_every == 0 or args.smoke:
            save_checkpoint(output / f"epoch_{epoch:06d}.pt", actor, normalizer, config, identity, epoch, report)
        if done >= steps:
            break

    save_checkpoint(output / "last.pt", actor, normalizer, config, identity, epoch, report)
    check_rl_compatible(output / "last.pt", config, identity)
    print("产物：%s（best %.5f）" % (output, best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
