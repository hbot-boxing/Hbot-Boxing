# atk 系列训练史（可复现版）

> 交接对象：要接手训练的人。
> 工作目录：`/home/yubin0813/robot_boxing`
> 所有结论都对应 `HoloMotion/results/` 下的真实目录，可自行复核。

---

## 0. 30 秒上手

```bash
cd /home/yubin0813/robot_boxing && source train/env.sh

# 一炉自博弈（最常见）：从当前最强 atk14 起，打 v2+v3 混合
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-atk14.json \
INIT=policy CKPT=results/atk14-stable/model_64.pt \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=64 MODE=selfplay \
OPPONENT_MIX=results/atk6/model_239.pt,results/atk4/model_96.pt \
OPPONENT_REFRESH=32 OPPONENT_POOL=2 CHECKPOINT_SECONDS=150 \
OUT=results/my-run-01 \
boxing train rl
```

跑完看结果：`boxing summary results/my-run-01`；导出见第 10 节。

---

## 1. 前置状态（这台机器已经有的，不要重装）

| 项 | 位置 | 说明 |
|---|---|---|
| Python 环境 | `.venv-holoboxing/bin/python` | 3.11.18 + torch 2.9.1+cu128 + warp 1.11.0。**唯一环境，删了整个项目停摆** |
| 底层控制器 | `models/holomotion-v2/` | 冻结的 50Hz 下层控制器，所有策略共用的 decoder |
| 资源 | `HoloMotion_assets/holoboxing/` | 场景、初始姿态、机器人 XML |
| 训练数据 | `HoloMotion/holoboxing/data/processed/combined/prepared` | AMP 参考动作（已 prepare 过，别重跑） |
| prior | `HoloMotion/results/boxing-prior/best.pt` | 32 维潜空间先验（已训好） |
| 评测镜像 | `horizonrobotics/holomotion:holoboxing-eval-v12-amd64` | 12.2 GB，`boxing match/validate/bench` 要用 |

从零搭环境（换机器才需要）见 `交接文档.md` 第 1–6 节。

**硬约束**：所有 checkpoint 都绑死这份下层控制器（`inputs.json` 里有 sha256）。换控制器 = 全部旧 checkpoint 作废。

---

## 2. 一炉训练由什么组成

```
起点 checkpoint  ×  奖励表(JSON)  ×  对手  ×  超参(explore*.json)  ×  轮数
```

五个都要写进命令，缺一个就会用默认值（默认值不可复现，见 §11 坑 1）。

| 变量 | 取值 | 含义 |
|---|---|---|
| `INIT` | `prior` / `sl` / `policy` / `resume` | 从哪起。改奖励/换对手 → `policy`；断点续训（保优化器+对手池）→ `resume` |
| `CKPT` | 上表对应的路径 | `INIT=policy` 时要给，注意宽度必须一致 |
| `MODE` | `standing` / `selfplay` / `paired` | 木桩 / 打冻结对手 / 双方都训 |
| `CONFIG` | `explore.json` / `explore2.json` / … | 噪声+熵，见 §3 |
| `UPDATES` | 64 / 128 / 256 | 一轮 ≈ 24×512 = 12288 条 rollout |
| `NUM_ENVS` | 512 | 8 GB 显存的上限；1024 会 OOM |
| `OPPONENT_MIX` | 逗号分隔的 `.pt` | 多对手混合（仅 `selfplay`） |
| `OPPONENT_REFRESH` | 32 / 64 / 96 / 384 | 多少轮换一个对手 |
| `CHECKPOINT_SECONDS` | 150 / 300 | 存档频率，决定能挑到多细的中间模型 |

耗时参考（RTX 4060 Laptop 8 GB，512 envs）：**64 轮 ≈ 6.5 min，128 轮 ≈ 12.5 min，256 轮 ≈ 25 min**。

---

## 3. 超参演进（只换了三处）

实际生效的公共超参（从 `results/atk13/config.json` 抄的，全部 run 一致）：

```
seed 43 · num_envs 512 · num_steps_per_env 24 · epochs 5 · minibatches 4
lr 1e-5（KL 自适应 1e-7~1e-2，desired_kl 0.01）· gamma 0.99 · lam 0.95 · clip 0.2
hidden [256,128] · decoder_init_gain 0.01 · noise 0.2
disc: coef 5.0 · lr 5e-5 · grad_penalty 5.0 · reward_scale 0.1
task_reward_weight 0.8 / style_reward_weight 0.2（AMP）
```

改过的只有噪声和熵：

| 配置文件 | init_noise_std | entropy_coef | 用在哪 | 效果 |
|---|---|---|---|---|
| `sample.json` | 0.1 | 默认 | atk1（官方基线默认） | 完全不动 |
| `explore.json` | **0.25** | 0.01 | atk2 → atk8 | 第一次打出命中 |
| `explore2.json` | 0.2 | 0.01 | atk10 起全部主力 | **定稿，后续都用它** |
| `explore3.json` | 0.45 | 0.03 | atk20-explore | 指标更差，弃 |
| `explore4.json` | 0.3 | 0.02 | atk21-left300 | 指标更差，弃 |

**结论：加噪声/加熵救不了 "不打拳"，别再调这两个。** 问题在奖励和对手，不在探索。

---

## 4. 奖励表：每一代改了什么（核心）

奖励代码在两个文件：

- `HoloMotion/holoboxing/training/envs/mujoco_rewards.py` —— 奖励**表**（名字、权重、参数）
- `HoloMotion/holoboxing/training/tasks/combat/mdp/rewards.py` —— 奖励**函数**（官方文件，我们加了自定义项）

运行时用环境变量 `HOLOBOXING_REWARD_SET=<json>` 覆盖权重/参数，路径相对 `HoloMotion/`，
所以写法是 `HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-atk14.json`。

### 4.1 定稿配方（atk14 起沿用）

`configs/rewards-atk14.json` 关键项：

| 项 | 值 | 为什么 |
|---|---|---|
| `impulse_hit_reward` | **150**，门槛 5 N·s，20 ms 积分 | 直接对齐官方判分（手碰头/躯干，法向冲量 ≥5 N·s） |
| `offensive_hit_reward_punch` | 150 | 官方"打中"信号 |
| `terminate_reward` | **3000**，判定高 0.30 m | 对齐官方 fall_height_m；1000 时模型敢自摔换分 |
| `vel_reward` | 1.5，sigma 0.25，目标速 1.2 m/s | 逼着往前走；**去掉"反向扣分硬 mask"**（atk8 修复） |
| `strike_reward` | 0.25 | 挥拳信号，**木桩模式必须设 0**（否则推木桩白拿钱） |
| `engagement_reward` | 1.2，理想间距 1.05 m | 防绕圈；实测命中瞬间 P95 间距 ≈ 0.85，atk20 起改 0.85 |
| `complete_punch_reward` | 0.8 | 完整出拳（0.5–1.0 m） |
| `alternating_punch_reward` | 5.0 | 鼓励左右交替；atk20 起要求"必须命中才算" |
| `hand_balance_reward` | 2.0 | 左右手使用均衡；atk20 起 4.0 |
| `facing_reward` | 0.2 | 面向对手（权重压很低，因为曾经导致"躲背后"） |
| `defensive_hit_penalty_punch` | -1.0 | 被打中扣分 |
| `action_rate_l2` / `foot_slip_penalty` | -0.05 / -0.05 | 平滑、防滑 |
| `energy_saving_penalty` / `joint_limit` | -1e-5 / 0 | 省电、关节限位 |

### 4.2 代号谱系（每次只改一处）

| 奖励 JSON | 相对上一版的唯一改动 | 用在 |
|---|---|---|
| （无 JSON，写死在 .py） | 官方 13 项 + impulse 150 + engagement + terminate 1000 | atk10 → atk13 |
| `rewards-atk14.json` | terminate 1000→**3000**，判定高 0.40→**0.30**，impulse 改成 **20 ms 积分** | atk14-stable（5 战全胜） |
| `rewards-atk17-left.json` | +`left_hand_shaping` 50（左手，门槛 1 N·s） | atk17-left* |
| `rewards-atk18-left5.json` | 左手门槛 1→**5 N·s**（只认过判分线的左手拳） | atk18-left5-stand |
| `rewards-atk19-left160.json` | 左手权重 50→**160**（高于右手主奖 150） | 未跑 |
| `rewards-atk20-stand.json` | alternating 需命中、hand_balance 4、engagement 0.85、vel 1.7 | atk20 木桩 |
| `rewards-atk20-play.json` | 同上，但 `strike_reward=0.25`（活对手专用） | atk20 自博弈 |

**木桩版 / 自博弈版必须分开文件**：木桩不还手，`strike_reward` 会变成白拿的钱。

### 4.3 JSON 与 .py 谁说了算（一个已经踩过的坑）

`_apply_overrides()` 只覆盖 JSON 里**按名字出现**的项，但一旦出现，**JSON 的权重和参数优先于 `.py`**。
而 `rewards-atk14.json` 之后派生的每一份 JSON 都是"atk14 全表"的拷贝 ⇒ 会把 `.py` 里后来调过的值**改回去**。

实例：`.py` 里 `active_hit_shaping_reward` 现在是 **8.0 / sigma 0.15**（11-06 为了"手真的够到"做的精度塑形），
但 `rewards-atk14 / atk17 / atk18 / atk19 / atk20*.json` 全部写着 **1.5 / sigma 1.0** ⇒ JSON 赢。
**也就是说 atk14 之后每一炉实际跑的都是 1.5/1.0，`.py` 那次精度强化从未生效。**

→ 改 `.py` 的参数时必须同步改 JSON，或者干脆只用 JSON、`.py` 不动。

---

## 5. 训练谱系全表

"轮数"= 该 run 的 `metrics.jsonl` 行数（= updates 完成数）；"末模型"= `training-result.json` 记录的最后存档。

### 5.1 第一代（11-03 ~ 11-07）

| 版本 | 日期 | 起点 | 对手 | 轮数/耗时 | 末模型 | 唯一改动 | 结果 |
|---|---|---|---|---|---|---|---|
| atk1（已删） | 11-03 | prior | 木桩 | 256 | — | sample.json，噪声 0.1 | **完全不动**，0 命中 |
| atk2（已删） | 11-03 | prior | 木桩 | 256 | — | explore.json，噪声 0.25 | 第 182 轮首次命中（8e-05） |
| atk3 | 11-03 23:24 | resume atk2/model_256 | 木桩 | 768/93 min | model_1024 | 续训拉长 | 命中峰值 0.00521；上真人 0 胜 |
| atk4（=v2，取 model_96） | 11-04 09:12 | atk3/model_1024 | **自己**（无种子） | 512/49 min | model_512 | 首次自博弈 | 11:8 —— 只因对手走进射程 |
| atk5（已删） | 11-04 | atk4/model_96 | 自己，pool 8 | 512 | — | 池大、不换对手 | 并发 bench 时 OOM 崩 |
| atk6（=v3，取 model_239） | 11-04 21:44 | atk4/model_96 | atk3/model_1024 | 384/32 min | model_384 | 换强对手 + pool 2 | 10:9，P90 2.14，0 摔 |
| atk7 | 11-04 22:45 | atk6/model_239 | atk3/model_1024 | 384/31 min | model_384 | 砍塑形奖励 | 只剩 3 命中，2:1 |
| atk8（=v4） | 11-05 11:07 | atk6/model_239 | atk3/model_1024 | 384/31 min | model_384 | 去掉 vel 硬 mask | 训练命中 0.024，实战 3:1000 自摔 / 5:13 输 |
| atk10 | 11-05 13:08 | atk8/model_384 | atk4/model_96 | 256/24 min | model_256 | **+impulse 40、terminate 5** | 0:0 绕圈不打（回避） |
| atk11 | 11-05 14:14 | atk8/model_384 | atk4/model_96 | 256/24 min | model_256 | impulse→150、terminate→1000、+engagement | **34:4 胜 v2**，P90 3.16 |
| atk12（已删） | 11-05 | atk11/model_101 | MIX v2+atk11 | 256 | — | 首次多对手混合 | 无有效结论，弃 |
| **atk13** | 11-05 16:59 | atk11/model_101 | MIX v2+v3 | 256/25 min | model_256（**用 model_73**） | MIX 换成 v2+v3，存档 150 s | **平台 9 胜 1 负，第 3 名** |
| **atk14-stable** | 11-07 20:05 | atk13/model_73 | MIX v3+v2 | 64/7 min | model_64 | `rewards-atk14.json` | **5 战全胜，0 摔**（33:7 / 12:0 / 3:0 / 36:5 / 16:3） |

### 5.2 左手线（11-09 ~ 11-10，进行中）

| 版本 | 日期 | 起点 | 对手 | 轮数/耗时 | 末模型 | 改动 | 结果 |
|---|---|---|---|---|---|---|---|
| atk17-left | 11-09 22:33 | atk14/model_64 | MIX v2+v3+atk13 | 45（手动停） | — | +左手塑形 50（1 N·s） | 半途停 |
| atk17-left-stand | 11-09 22:47 | atk14/model_64 | 木桩 | 128/12 min | model_128 | 同上，看纯执行 | 命中峰值 0.01123@114 |
| atk17-left-sp2 | 11-09 23:07 | 上一条 model_128 | MIX v2+v3+atk13，pool 3 | 128/13 min | model_128 | 加回自博弈 | — |
| atk17-left-sp3 | 11-09 23:46 | 上一条 model_128 | MIX atk3+v3 | 128/13 min | model_128 | 换对手为 atk3 大模型 | — |
| （导出 atk17-stand.onnx） | 11-10 10:20 | — | atk4 | — | — | — | **3:9 输**，不如 atk14 |
| atk18 | 11-06 15:18 | atk13/model_73 | MIX v2+v3 | 128/12 min | model_128 | +stall_penalty(2 s/40)、+score_diff | 11:8 胜 v3，1:3 输 atk11 |
| **atk18-left5-stand** | 11-10 17:45 | atk17-left-stand/model_128 | 木桩 | 128/13 min | model_128 | 左手门槛 1→**5 N·s** | **训练命中峰值 0.01392@99，历史最高** |
| **atk18-left6** | 11-10 18:14 | atk18-left5-stand/model_128 | MIX atk3+v3，refresh 96 | 128/13 min | model_128 | 换对手 | **7:8 输 v2，12:8 胜 v3** |
| atk19-left160 | 11-10 17:57 | — | — | 未跑 | — | 左手权重 50→160 | 只写了 JSON |
| **atk20-stand / atk20-play** | 11-10 18:42~ | atk18-left 系列 | 木桩 / 自博弈 | 进行中 | — | alternating 需命中、balance 4、engagement 0.85、vel 1.7 | 18:48 起跑，结果未出 |

### 5.3 11-06 那一批单变量小实验（每个 64 轮 / 6 min，全部无效）

| 版本 | 唯一改动 | 训练命中峰值 |
|---|---|---|
| atk20-explore | explore3.json（噪声 0.45 / 熵 0.03） | 0.00146 |
| atk21-left300 | explore4.json（噪声 0.3 / 熵 0.02） | 0.00415 |
| atk24-base | 基线（HAND_PENALTY=0） | 0.01025 |
| atk24-penalty | `HOLOBOXING_HAND_PENALTY=1.0` | 0.01147 |
| atk24-paired | `MODE=paired`（双方都训） | 0.00220 |
| atk28-head | +head_hit 奖励 | 0.01147 |
| atk29-term | 改 terminate | 0.01147 |
| atk30-aim | 加瞄准项 | 0.01196 |

这批指标几乎一样 —— **说明这些变量根本不是瓶颈，白跑的典型**。

---

## 6. 战绩记录（本地对战，确定性对局，换对手而不是换 seed）

| 对局 | 红 | 蓝 | 比分 | P90 冲量 | 说明 |
|---|---|---|---|---|---|
| match-1104-091529 | v2 | v2 | 11:8 | 1.86 | atk4 |
| match-1104-215805 | v3 | v3 | 10:9 | 2.14 | atk6，0 摔 |
| match-1105-100316 | atk7 | atk7 | 2:1 | 1.53 | 砍塑形后掉球 |
| match-1105-111013 | v4 | v4 | 3:1000 | 4.63 | **自摔被 KO（1000 分）** |
| match-1105-112312 | v4 | v3 | 5:13 | 3.77 | v4 被 v3 打穿 |
| match-1105-132026 | atk10 | v4 | 0:0 | 0.00 | 回避，不打 |
| match-1105-153154 | atk11 | v2 | **34:4** | 3.16 | 第一次稳定压制 v2 |
| match-1105-144643 | v3 | atk11 | 6:20 | 4.69 | |
| match-1107-200720 | atk14 | v2 | **33:7** | 3.64 | |
| match-1107-201215 | atk14 | v3 | **12:0** | 3.75 | |
| match-1109-083122 | v2 | atk14 | 5:36 | 3.26 | 换边同样赢 |
| match-1110-102024 | atk17-stand | v2 | **3:9** | 2.27 | 左手线暂时更弱 |
| match-1110-181859 | atk18-left6 | v2 | 7:8 | 2.84 | |
| match-1110-182428 | v3 | atk18-left6 | 8:12 | 4.07 | |

平台口径：**atk13（`results/atk13-73.onnx`）提交后 9 胜 1 负、总排名第 3**；atk14 未提交。

---

## 7. 已被证伪的路线（别重走）

1. **只加噪声/熵**（atk20-explore、atk21-left300）：行为不变，指标抖动。
2. **清理塑形奖励**：命中从 0.024 掉到 3 次，直接废。
3. **让训练对手太强**（atk8 打 atk3）：训练命中高，实战 5:13 输。
4. **impulse 用 5 ms 单步力 × 0.02**：高估 4 倍，等价于鼓励"轻碰"。必须 **20 ms 积分**。
5. **木桩模式留 `strike_reward`**：推木桩白拿钱，学出一套"推人"动作。
6. **加头部奖励**：实测头接触只有 11 次（躯干 1291 次），且一次都没过 5 N·s 判分线，奖励根本发不出去，练不出来。
7. **把网络升到 [512,256]**（ice 线）：命中不升反降，且与 [256,128] 的 atk 系列**无法互相对练**（`load_state_dict` 宽度不匹配），白断对手池。
8. **`stall_penalty` 的 interval 写 5 s**：超出 `gamma=0.99` 的 ~2 s 视野，拿不到梯度，等于没写。改成 2 s 才生效。
9. **官方奖励 + AMP style 优先**（style 0.2 / task 0.8 但 style 实际主导）：ice/v0 全线打不出拳，`v0-heavy` 还 1:1001 自摔，`ice4-head` 0:1001，`ice6-sl-rl` 0:8。**这条线整体失败，别再从官方原始配方起步。**

---

## 8. 复现当前最强

**可用的本地对手（全部 `[256,128]`，路径相对 `HoloMotion/`）**

```
results/atk4/model_96.pt          = v2（平台老 baseline，主力陪练）
results/atk6/model_239.pt         = v3（比 v2 强，主力陪练）
results/atk3/model_1024.pt        = 木桩大模型（只会站桩，但会还手位姿）
results/atk11/model_101.pt        = 第一代压制 v2 的策略
results/atk13/model_73.pt         = 提交版（平台 9 胜 1 负）
results/atk14-stable/model_64.pt  = 目前最稳（5 战全胜 0 摔）
```

### 8.1 atk13（有平台战绩，第 3 名）

```bash
cd /home/yubin0813/robot_boxing && source train/env.sh

# 第一步：atk13 从现存 atk11/model_101 起
# 注意：atk11 当时的奖励权重是直接改 .py 的，没有 JSON，权重无法 100% 还原；
#      想严格复现，用 atk13 的 reward-config 快照反推，或直接从 atk13/model_73 往下走
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=256 MODE=selfplay \
INIT=policy CKPT=results/atk11/model_101.pt \
OPPONENT_MIX=results/atk4/model_96.pt,results/atk6/model_239.pt \
OPPONENT_REFRESH=128 OPPONENT_POOL=2 CHECKPOINT_SECONDS=150 \
OUT=results/atk13-repro \
bash train/03_rl.sh

# 挑分数：训练内 impulse 峰值在第 ~79 轮 → 用 model_73
bash train/04_export.sh results/atk13-repro/model_73.pt results/atk13-repro.onnx
```

注意：**不要用最后一轮**。atk13 的 `model_73` 明显强于 `model_256`，挑点靠 `boxing summary` + 本地对战。

### 8.2 atk14（目前最稳，5 战全胜）

```bash
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-atk14.json \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=64 MODE=selfplay \
INIT=policy CKPT=results/atk13/model_73.pt \
OPPONENT_MIX=results/atk6/model_239.pt,results/atk4/model_96.pt \
OPPONENT_REFRESH=32 OPPONENT_POOL=2 CHECKPOINT_SECONDS=150 \
OUT=results/atk14-repro \
bash train/03_rl.sh
```

### 8.3 左手线（未收敛，正在做）

```bash
# 木桩阶段：先把左手叫醒（5 N·s 硬门槛）
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-atk18-left5.json \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=128 MODE=standing \
INIT=policy CKPT=results/atk14-stable/model_64.pt \
SEED=43 CHECKPOINT_SECONDS=150 OUT=results/my-left-stand bash train/03_rl.sh

# 自博弈阶段：拿木桩阶段最后模型，接活对手
HOLOBOXING_REWARD_SET=holoboxing/training/configs/rewards-atk18-left5.json \
CONFIG=holoboxing/training/configs/explore2.json \
NUM_ENVS=512 UPDATES=128 MODE=selfplay \
INIT=policy CKPT=results/my-left-stand/model_128.pt \
OPPONENT_MIX=results/atk3/model_1024.pt,results/atk6/model_239.pt \
OPPONENT_REFRESH=96 OPPONENT_POOL=2 SEED=43 CHECKPOINT_SECONDS=150 \
OUT=results/my-left-sp bash train/03_rl.sh
```

---

## 9. 怎么读一炉训练（别被指标骗）

```bash
boxing summary results/<dir>        # 单次训练逐轮指标
boxing versions                     # 所有版本 + 所有对战汇总表
.venv-holoboxing/bin/python tools/versions.py > /tmp/ver.txt
```

关键字段：

| 字段 | 含义 | 判断 |
|---|---|---|
| `ego/reward/impulse_hit_reward` | 20 ms 积分命中（最贴官方判分） | **主指标**，看峰值出现轮次 |
| `ego/reward/offensive_hit_reward_punch` | 打中次数 | 次指标 |
| `ego/fallen_fraction` | 摔倒比例 | 必须 ≈0，涨了就是在换分 |
| `ego/task_reward` | 总任务奖励 | 只做参考，可被塑形撑起来 |
| `ego/entropy` | -30 左右正常 | 突然暴涨 = 策略崩了 |

**三条铁律**：
1. 训练指标只用来**挑 checkpoint**，最终判断一律靠本地对战（`boxing match`）。
2. 指标峰值轮次 ≠ 最后一轮，`CHECKPOINT_SECONDS=150` 就是为了留下峰值附近的模型。
3. 木桩上冲得高但实战不涨 = 塑形过拟合，看 §7 第 5 条。

---

## 10. 导出 → 自检 → 提交

```bash
# 导出（同时产出 -bpu.onnx 端侧剪枝版，并逐帧对齐验证）
bash train/04_export.sh results/<run>/model_73.pt results/<name>.onnx

# 官方同款格式检查 + 端侧算子检查（两道门禁，全 PASS 才能交）
bash tools/preflight.sh results/<name>-bpu.onnx

# 完整推理链时延（必须 ≤10 ms）
boxing bench results/<name>-bpu.onnx

# 本地对战验证（红蓝都要试）
boxing match results/<name>-bpu.onnx results/atk4-c96-bpu.onnx
boxing match results/atk6-v3-bpu.onnx results/<name>-bpu.onnx

# 批量对多个对手
.venv-holoboxing/bin/python tools/batch_eval.py \
  --model results/<name>-bpu.onnx \
  --opponents results/atk4-c96-bpu.onnx results/atk6-v3-bpu.onnx \
  --swap --out results/batch-<name>
```

硬指标（不可协商）：输入 `obs[1,1097]` / 输出 `target_pose[1,225]` / ≤50 MB / ≤10 ms。
实测 atk 系列 ONNX 约 2.36 MB、4.1 ms，余量很大。

---

## 11. 坑（按踩到的顺序）

1. **JSON 与 `.py` 是双向坑**：JSON 没写的项会静默用 `.py` 当前值（不可复现）；
   JSON 写了的项又会盖掉 `.py` 的新调参（§4.3）。**改参数必须两处一起改**，每份 JSON 都写全表。
2. **reward JSON 路径相对 `HoloMotion/`**：脚本会 `cd $REPO`，写成 `configs/...` 会找不到。
3. **宽度必须一致**：`[256,128]` 的起点不能配 `[512,256]` 的对手，报
   `size mismatch for latent_policy.0.weight`。atk 系列全 `[256,128]`，ice 系列 `[512,256]`，两条线不能混。
4. **`OUT` 目录必须不存在或为空**，否则脚本直接退出（防覆盖）。
5. **`OPPONENT_MIX` 必须是已存在的 `.pt`**，路径相对 `HoloMotion/`。
6. **训练时别跑 bench/match**：显存会撞，atk5 就是这么崩的。
7. **`.runtime/` 1.6 GB 是中间副本**，脚本正常退出会自动删；异常退出会留下，手动 `rm -rf` 即可（确认没有训练在跑）。
8. **跑完别忘了归档奖励 JSON**：run 目录里只存了 `.py` 快照，**不包含** `HOLOBOXING_REWARD_SET` 指向的 JSON。
   建议：JSON 命名和 run 名对齐（`rewards-<run>.json`），并在 `交接笔记` 里记一行命令。
9. 更多报错对照表见 `交接-训练失败原因总表.md`（A 启动 / B 监督学习 / C 奖励代码 / D 静默白跑）。

---

## 12. 文件清单

| 类别 | 路径 |
|---|---|
| 训练脚本 | `train/env.sh` · `01_prepare.sh` · `02_prior.sh` · `02_sl.sh` · `03_rl.sh` · `04_export.sh` |
| 超参 | `HoloMotion/holoboxing/training/configs/explore*.json` |
| 奖励表 | `.../configs/rewards-*.json` |
| 奖励函数 | `HoloMotion/holoboxing/training/envs/mujoco_rewards.py`、`.../tasks/combat/mdp/rewards.py` |
| 训练结果 | `HoloMotion/results/<run>/`（`config.json` 生效超参、`inputs.json` 参数+资源 sha、`metrics.jsonl` 逐轮、`training-result.json`、`reward-config/` 快照） |
| 对战数据 | `HoloMotion/results/match-*/` |
| 汇总工具 | `tools/versions.py` · `match_stats.py` · `batch_eval.py` · `blind_test.py` · `preflight.sh` |
| 其他文档 | `交接文档.md`（从零装环境）· `交接-训练失败原因总表.md`（报错对照）· `train/README-ice.md`（ice 线复盘） |