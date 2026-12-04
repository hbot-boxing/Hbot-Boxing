# H-Bot 1v1 拳击策略：仿真训练、评测与端侧部署

> H-Bot 地平线机甲巅峰赛·赛题二。团队项目：模型由合作方训练，本仓库负责观测/动作适配、训练与评测工具链、ONNX 导出校验、回放分析和 RDK S600 端侧调研。

## 1. 项目概览

Unitree G1 戴拳套的 1v1 拳击对抗。官方采用两层控制架构：

- **高层策略**：输入 `obs[1,1097]`，输出 `target_pose[1,225]`（25 个关键点 × 位置 3 + X 轴 3 + Z 轴 3）。
- **下层控制器**：HoloMotion 2.0，固定模型 `model_10500.onnx`，由主办方统一提供。

硬约束：

| 项 | 要求 |
| --- | --- |
| 模型文件 | 严格小于 50,000,000 字节 |
| 完整推理链 | 平均 ≤ 10 ms（初赛 RTX 5090，决赛 RDK S600） |
| 场地/时长 | 5 m × 5 m，单回合 60 s |
| 有效手击 | 20 ms 窗口法向冲量 ≥ 5 N·s，同手间隔 ≥ 200 ms |
| 倒地 | 骨盆/躯干原点低于 0.30 m 且持续 3 s 判 KO |

## 2. 我负责的部分

- 环境接入、观测切分与动作还原适配器，保证训练与推理共用同一份接口。
- PPO 训练入口、奖励注册表接入与训练配置。
- ONNX 导出、PyTorch/ONNX 数值一致性校验、官方镜像 `--validate` 与本地对战。
- 10/18/20 局评测口径、对局汇总、回放分析与可视化服务。
- 阶段门禁脚本、验收流水线、RDK S600 算子与 BPU 支持调研。
- 交接材料整理、奖励版本对比与实验登记。

## 3. 结果

| 指标 | 数值 | 口径 |
| --- | --- | --- |
| 对局战绩 | 9 胜 1 平 0 负 | 10 个对手各 1 局，奇偶局换边 |
| 有效手击 | 178 | 同口径 10 局累计 |
| 被打 | 29 | 同口径 10 局累计 |
| 我方倒地 | 0 | 同口径 10 局累计 |
| 最终模型大小 | 2,359,997 字节 | `submit/final1269.onnx` |
| 早期版本完整链耗时 | 4.29 ms | 本机基准，非最终候选 |

说明：

- 178 次有效手击中 149 次来自四个旧我方策略，不能外推为对所有强手都有优势。
- 最终候选的完整链 ≤10 ms 验收未完成；端侧耗时必须以 RDK S600 实机 `hrt_model_exec` 为准。
- 结果来自合作方训练的模型，本仓库负责评测与部署链路；仓库不把团队成绩写成个人训练成果。

演示回放：[assets/demo/replay_showcase.mp4](assets/demo/replay_showcase.mp4)

## 4. 技术栈

Python、PyTorch、MuJoCo、NVIDIA Warp、PPO/AMP、ONNX/onnxruntime、Docker、RDK S600 BPU、Bash。

## 5. 数据流

```text
官方仿真观测 obs[1097]
        │
        ▼
高层策略（MLP）
        │
        ▼
target_pose[225] ──► HoloMotion 2.0 固定下层控制器 ──► 关节控制
        │
        └──► ONNX Runtime（提交/端侧）
```

评测链路：

```text
checkpoint ──► ONNX 导出 ──► 接口/数值校验 ──► 官方镜像对局 ──► 汇总与回放
```

## 6. 快速开始

### 6.1 取得官方代码与资源

```bash
git clone --depth 1 https://github.com/HorizonRobotics/HoloMotion.git /mnt/hbotdata/tmp/HoloMotion
ln -sfn /mnt/hbotdata/tmp/HoloMotion/holoboxing ./holoboxing

docker pull horizonrobotics/holomotion:holoboxing-eval-v12-amd64
```

资源包放到 `/mnt/hbotdata/tmp/HoloMotion/thirdparties/HoloMotion_assets/holoboxing`；底层控制器按官方 `holoboxing/evaluation/frozen-model.json` 下载到 `/mnt/hbotdata/tmp/HoloMotion/models/holomotion-v2`，并用官方 `verify_bundle` 校验。

### 6.2 Python 环境

```bash
pip install --user virtualenv
python3 -m virtualenv --system-site-packages "$HOME/hb-env"
"$HOME/hb-env/bin/pip" install \
  warp-lang==1.11.0 mujoco==3.5.0 mujoco-warp==3.5.0 \
  onnx==1.18.0 onnxruntime-gpu==1.22.0 PyYAML==6.0.2 \
  omegaconf loguru tabulate h5py scipy tqdm gdown huggingface_hub

source scripts/train_env.sh
```

`MALLOC_*` 必须在 Python 进程启动前生效，因此 `train_env.sh` 只能 `source`，不能直接执行。

### 6.3 训练、导出与评测

```bash
# 训练
"$HB_PY" -m src.train.train --config src/train/configs/ppo.yaml --updates 16

# 导出 ONNX
"$HB_PY" -m src.export.export_onnx --ckpt outputs/train/ckpt_0016.pt --out submit/model.onnx

# 官方镜像校验与对战
scripts/run_validate.sh submit/model.onnx --benchmark
scripts/run_match.sh submit/model.onnx models/atk11_20261105.onnx outputs/eval/match

# 一键验收：ckpt → ONNX → 校验 → 测速 → 简报
scripts/accept.sh outputs/train/ckpt_0016.pt
```

## 7. 目录结构

```text
H-Bot/
├── README.md
├── CLAUDE.md                 # 项目协作规范
├── configs/                  # 奖励配置
├── docs/                     # 规则、架构、评测口径、实验登记
├── src/
│   ├── adapters/             # obs[1097] 切分 / target_pose[225] 还原
│   ├── models/policy.py      # 高层策略网络
│   ├── train/                # PPO 训练入口与奖励
│   ├── eval/                 # torch 原生对战评测
│   └── export/               # ONNX 导出与一致性校验
├── scripts/                  # 环境、训练、校验、对局、验收脚本
├── tools/                    # 门禁、探针、汇总、回放与端侧检查
├── specs/                    # 任务规格
├── assets/demo/              # 演示回放
├── submit/                   # 提交模型（不入库）
├── models/                   # 对手/基线模型（不入库）
├── handover/                 # 合作方交接材料（不入库）
└── outputs/                  # 训练/评测产物（不入库）
```

## 8. 关键经验

1. **先确认底层能力**：高层只输出目标位姿，会不会走由固定下层控制器决定；判断策略是否移动看骨盆目标是否平移，不看腿部画面。
2. **指标先读写入代码**：奖励按函数体、有效权重和覆盖配置解释，不按名称或旧版本推断。
3. **探针先行**：限幅、奖励、参考库、观测、控制器改动先跑分钟级探针，失败即停。
4. **评测口径固定**：默认 10 局，差异 <20% 不作结论；20 局只用于最终候选复核。
5. **行为先看回放**：位移统计按回合分段，排除 reset 边界；单帧异常先查重置。
6. **权重不跨赛复用**：接口、观测布局和下层控制器一变，模型即失效；可复用的是训练、评测与部署管线。

## 9. 文档索引

- [比赛详情](docs/比赛详情.md) — 规则、接口、提交约束
- [任务文档](docs/任务文档.md) — 阶段分解与里程碑
- [架构文档](docs/架构文档.md) — 两层控制架构与数据流
- [阶段审查文档](docs/阶段文档/阶段审查文档.md) — 契约与门禁权威来源
- [训练改动清单](docs/阶段文档/训练改动清单与预期检验-20261106.md) — 改动、预期、回退与失败判定
- [实验登记表](docs/阶段文档/训练路线/04-RL-策略微调整.md) — EXP 编号与结论
- [评测口径](docs/阶段文档/训练路线/07-主线-评测口径与稳定性-20261114.md) — 固定种子、多对手、换边
- [对手池](docs/对手池与选优规则.md) — 评测对手与选优规则
- [验收流水线](docs/验收流水线使用说明.md) — ckpt 到提交前的自动检查
- [RDK S600 端侧调研](docs/RDK-S600-端侧调研.md) — 算子支持与量化约束
- [偏离登记](docs/偏离登记.md) — 与官方训练配置的差异

## 10. 仓库分层

| 层级 | 内容 | 是否入库 |
| --- | --- | --- |
| 公开层（面试/二次比赛） | README、`src/`、`scripts/`、`tools/`、`configs/`、`docs/` 当前主线文档、`assets/demo/` | 是 |
| 自用层（本地） | `docs/学习记录/`、`handover/`、`outputs/`、`models/`、`submit/`、权重/数据/日志 | 否，`.gitignore` 已排除 |

## 11. 边界与声明

- 官方代码、资源包、底层控制器、评测镜像均不入库，只通过官方入口获取。
- 模型由合作方训练；本仓库的贡献是接口适配、训练/评测工具链、ONNX 导出校验、回放与端侧调研。
- 比赛已结束。仓库保留用于复盘、二次比赛起步和工程展示，不包含任何官方受限资产。
