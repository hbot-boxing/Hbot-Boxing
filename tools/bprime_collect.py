#!/usr/bin/env python3
"""B' 数据收集：atk11 冻结策略驱动本体，录 (raw obs 1097, action 225)。

用途：给「蒸馏 atk11 + 左右镜像增强」提供示范数据。只有 atk11（及其自博弈对手快照）
在决策，环境不做梯度更新，也不训练任何东西。

用法：
    source scripts/train_env.sh
    $HB_PY tools/bprime_collect.py --verify-mirror          # 只做镜像一致性校验
    $HB_PY tools/bprime_collect.py --steps 1000 --num-envs 64 \\
        --output /mnt/hbotdata/tmp/bprime-atk11-64x1000

产物：<output>/dataset.hdf5（obs / action / done / episode_step）+ <output>/meta.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HOLOMOTION = "/mnt/hbotdata/tmp/HoloMotion"
DEFAULT_ASSETS = f"{HOLOMOTION}/thirdparties/HoloMotion_assets/holoboxing"
DEFAULT_LOWER = f"{HOLOMOTION}/models/holomotion-v2"
DEFAULT_CHECKPOINT = "/mnt/hbotdata/tmp/home-downloads/atk11-final/checkpoint.pt"

if HOLOMOTION not in sys.path:
    sys.path.insert(0, HOLOMOTION)

from holoboxing.training.tasks.combat.config.sandbag import AGENTS, ROLES, TrainConfig  # noqa: E402
from holoboxing.training.rsl_rl.modules.normalization import (  # noqa: E402
    ActorNormalizer,
    unpack_actor_observations,
)
from holoboxing.training.spherical_actor import actor_from_state  # noqa: E402
from holoboxing.training.spherical_rl import SphericalActorCritic  # noqa: E402

from tools.mirror_obs_action import mirror_obs, mirror_vec3  # noqa: E402


def build_policy(policy_state, spec, config, normalizer_state, device):
    actor = actor_from_state(policy_state, spec, config)
    policy = SphericalActorCritic(actor, config)
    if normalizer_state is None:
        raise ValueError("A pool snapshot must ship its own actor normalizer")
    normalizer = ActorNormalizer()
    normalizer.load_state_dict(normalizer_state, strict=True)
    return policy.to(device).eval(), normalizer.to(device).eval()


def load_ego(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = TrainConfig(**saved["config"])
    state = {
        key.removeprefix("taskpolicy_ego."): value
        for key, value in saved["policy"].items()
        if key.startswith("taskpolicy_ego.")
    }
    prefix = "actor_ego."
    normalizer_state = {
        key[len(prefix) :]: value
        for key, value in saved["normalizers"].items()
        if key.startswith(prefix)
    }
    policy, normalizer = build_policy(
        state, saved["policy_spec"], config, normalizer_state, device
    )
    # 校验 critic / std 也一致：载入完整 policy 才能确认与发布权重逐位相同。
    policy.load_state_dict(saved["policy"], strict=True)
    return policy, normalizer, saved


def load_pool_opponent(saved, device):
    snapshots = saved["opponent_pool"]["snapshots"]
    if not snapshots:
        raise ValueError("Checkpoint ships an empty opponent pool")
    index = int(saved["opponent_pool"]["selected"])
    snapshot = snapshots[index]
    policy, normalizer = build_policy(
        snapshot["actor"],
        saved["policy_spec"],
        TrainConfig(**saved["config"]),
        snapshot["normalizer"],
        device,
    )
    print("对手快照 iteration=%s sha=%s" % (snapshot["iteration"], snapshot["sha256"][:12]))
    return policy, normalizer


def build_env(args, device):
    from holoboxing.data.contract import CompetitionAssets
    from holoboxing.training.envs.mujoco_env import MujocoSandbagEnv
    from holoboxing.training.resources import resolve_resources
    from holoboxing.training.standing_reference import WorldStandingReference
    from holoboxing.training.resources import load_neutral_reference

    assets = CompetitionAssets.load(Path(args.assets))
    _, paths, _ = resolve_resources(Path(args.assets), Path(args.lower))
    runtime = Path(args.runtime or (Path(args.output) / ".runtime"))
    runtime.mkdir(parents=True, exist_ok=True)
    standing = None
    if args.opponent == "standing":
        reference = load_neutral_reference(paths["lower_onnx"], paths["arena_scene"])
        standing = WorldStandingReference(reference, args.num_envs, device)
    return MujocoSandbagEnv(
        assets,
        paths,
        args.num_envs,
        device,
        runtime,
        args.seed,
        standing_reference=standing,
    )


@torch.no_grad()
def act(policy, normalizer, role, packed):
    current, task, history = unpack_actor_observations(packed)
    normalized = normalizer({"self": current, "task": task, "history": history})
    return policy.execute(role, policy.actor_mean(role, normalized))


@torch.no_grad()
def pack_obs(observations):
    return torch.stack(
        [observations[a]["task_policy"] for a in AGENTS], 1
    ).flatten(0, 1)


@torch.no_grad()
def check_mirror_against_env(env):
    """世界系镜像 → reframe 后，必须等于 reframe 后再镜像（§115 失败判定）。"""
    from holoboxing.training.tasks.combat.mdp.geometry import reframe_c

    position = env.measured["position"]
    quaternion = env.measured["quaternion"]
    num_envs = position.shape[0] // 2
    opponent = position.reshape(num_envs, 2, 5, 3).flip(1).flatten(0, 1)
    if env.history is None:
        raise RuntimeError("Environment has no observation history yet")
    reference = reframe_c(env.history, position, quaternion, opponent)
    zeros = reference["history"].new_zeros(reference["history"].shape[0], 2)
    packed = torch.cat((reference["history"], reference["task"][:, -15:], zeros), -1)
    # env.history 是世界系原始帧，同一套逐块规则对世界系同样成立，可直接镜像。
    raw = torch.cat((env.history.reshape(env.history.shape[0], -1), zeros.new_zeros(zeros.shape[0], 17)), -1)
    flip = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=packed.device))
    mirrored = reframe_c(
        mirror_obs(raw)[:, :1080].reshape(-1, 10, 108),
        (flip @ position.transpose(-1, -2)).transpose(-1, -2),
        quaternion * torch.tensor([1.0, -1.0, 1.0, -1.0], device=packed.device),
        mirror_vec3(opponent),
    )
    expected = mirror_obs(packed)
    err_history = float(
        (expected[:, :1080] - mirrored["history"]).abs().max()
    )
    err_task = float((expected[:, 1080:1095] - mirrored["task"][:, -15:]).abs().max())
    print("镜像一致性：history 最大误差 %.2e / 对方位置 最大误差 %.2e" % (err_history, err_task))
    return err_history < 1e-4 and err_task < 1e-4


def main():
    parser = argparse.ArgumentParser(description="B' atk11 冻结策略示范数据收集")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--opponent", choices=("pool", "standing"), default="pool")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000, help="每个环境的决策步数")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--assets", default=DEFAULT_ASSETS)
    parser.add_argument("--lower", default=DEFAULT_LOWER)
    parser.add_argument("--output", default="/mnt/hbotdata/tmp/bprime-atk11")
    parser.add_argument(
        "--runtime",
        default="",
        help="下层控制器 ONNX 导出缓存目录（默认 <output>/.runtime；复用已有导出可省 1.6 GB）",
    )
    parser.add_argument("--chunk", type=int, default=50, help="每多少步落盘一次")
    parser.add_argument("--verify-mirror", action="store_true", help="只跑镜像一致性校验")
    args = parser.parse_args()

    device = torch.device(args.device)
    ego_policy, ego_normalizer, saved = load_ego(args.checkpoint, device)
    opponent = None
    if args.opponent == "pool":
        opponent = load_pool_opponent(saved, device)
    env = build_env(args, device)
    observations = env.reset()

    def policy_actions(observations):
        return {
            AGENTS[0]: act(ego_policy, ego_normalizer, "ego", observations[AGENTS[0]]["task_policy"]),
            AGENTS[1]: (
                torch.zeros(args.num_envs, 225, device=device)
                if opponent is None
                else act(opponent[0], opponent[1], "opponent", observations[AGENTS[1]]["task_policy"])
            ),
        }

    if args.verify_mirror:
        ok = True
        for _ in range(3):
            observations, _, _, _ = env.step(policy_actions(observations))
        ok &= check_mirror_against_env(env)
        print("结论：" + ("PASS" if ok else "FAIL"))
        env.close()
        return 0 if ok else 1

    import h5py

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = 2 * args.num_envs
    total = rows * args.steps
    handle = h5py.File(output / "dataset.hdf5", "w")
    dataset_obs = handle.create_dataset(
        "obs", (total, 1097), dtype="float32", chunks=(min(4096, total), 1097)
    )
    dataset_action = handle.create_dataset(
        "action", (total, 225), dtype="float32", chunks=(min(4096, total), 225)
    )
    dataset_done = handle.create_dataset("done", (total,), dtype="bool")
    dataset_episode_step = handle.create_dataset("episode_step", (total,), dtype="int32")

    started = time.time()
    written = 0
    for step in range(args.steps):
        actions = policy_actions(observations)
        packed_obs = pack_obs(observations)
        episode_step = env.episode_length_buf.clone()
        observations, _, done, _ = env.step(actions)
        packed_action = torch.stack([actions[a] for a in AGENTS], 1).flatten(0, 1)
        packed_done = done.repeat_interleave(2)
        packed_step = episode_step.repeat_interleave(2)
        end = written + rows
        dataset_obs[written:end] = packed_obs.cpu().numpy()
        dataset_action[written:end] = packed_action.cpu().numpy()
        dataset_done[written:end] = packed_done.cpu().numpy()
        dataset_episode_step[written:end] = packed_step.cpu().numpy()
        written = end

        if (step + 1) % args.chunk == 0 or step + 1 == args.steps:
            handle.flush()
            elapsed = time.time() - started
            print(
                "step %d/%d  转场 %d  用时 %.1fs  %.0f 转场/s  重置 %d"
                % (
                    step + 1,
                    args.steps,
                    written,
                    elapsed,
                    written / max(elapsed, 1e-6),
                    int(done.sum()),
                ),
                flush=True,
            )

    handle.close()
    meta = {
        "source": str(Path(args.checkpoint).resolve()),
        "source_iteration": int(saved.get("iteration", -1)),
        "opponent": args.opponent,
        "num_envs": args.num_envs,
        "steps_per_env": args.steps,
        "transitions": total,
        "seed": args.seed,
        "row_layout": "2*env+role, role=0 robot_A(ego) / 1 robot_B(opponent)",
    }
    (output / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("写出 %s（%d 转场，%.0f s）" % (output / "dataset.hdf5", total, time.time() - started))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
