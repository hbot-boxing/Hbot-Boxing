# Spec：拳击策略自主迭代至通过四台阶门禁

> 生成日期：2026-11-14 ｜ 状态：待用户批准后执行
> 唯一进度口径来源：[00-总览.md「四台阶」](file:///home/yjh/H-Bot/docs/阶段文档/训练路线/00-总览.md)
> 验收口径来源：[06 §7.7](file:///home/yjh/H-Bot/docs/阶段文档/训练路线/06-出拳塑性.md)

---

## 1. 目标与判据（把「过关」翻译成数字）

四台阶现状（本轮开始前实测，非估算）：

| 台阶 | 判据 | 当前值 | 状态 |
| --- | --- | --- | --- |
| 3 会打拳（必须达到） | 官方 match 有效手击 > 0（≥5 N·s，每手 200 ms 冷却） | 红方局 4、蓝方局 1 | ✅ 已达成 |
| 4 会进攻（本轮目标） | ① 射程内（≤0.9 m）≥ 3 s/局；② 出拳频率 ≥ 1 次/2 s（60 s ≥ 30 次）；③ 摔倒 0 | ① 47.8 s / 36.6 s ✅；② 未测（待本轮首次测量）；③ 0 ✅ | ❌ 未达成 |

约束项（不达标即本轮作废，不作为「锦上添花」）：
- 摔倒/KO 次数必须为 0（官方判据：骨盆 < 0.30 m 连续 3 s）。
- 对 atk11 必须红、蓝各打一局，单局比分不单独作结论。
- 被对手有效手击数作为「主动防守」的观察项：基线 50 / 26，目标 ≤ 基线，锦上添花是 ≤ 15。

达到第 4 级即停止训练，产出最终 checkpoint + ONNX + 对比表。

---

## 2. 已确认的环境事实（实测，非推断）

| 项 | 实测值 |
| --- | --- |
| GPU | RTX 4060 Laptop，8 GB，CUDA 可用 |
| 内存 | 15 GB 总，可用约 10 GB |
| 磁盘 | `/mnt/hbotdata` 可用 3.8 GB（每炉产物约 0.75~1.7 GB）；根分区 7.9 GB |
| 训练入口 | `$HB_PY -m holoboxing.training.train_rl`（`source scripts/train_env.sh`） |
| 单炉耗时 | 150 轮 / 64 env ≈ 480 s，显存峰值约 7 GB |
| 导出入口 | `$HB_PY -m holoboxing.training.export --checkpoint X --output Y`（`max_abs_error` 3.99e-06） |
| 对局入口 | docker `... match /inputs/red.onnx /inputs/blue.onnx --output-dir /results`，单局约 2~4 min |
| 对手 | 固定 `/mnt/hbotdata/tmp/atk11.onnx`（sha256 87af0e40ce76…） |
| 基线产物 | `/mnt/hbotdata/tmp/boxing-rl-left150/model_150.pt`（EXP-29 配方，历史最好命中） |
| 基线对局 | `/mnt/hbotdata/tmp/match_baseline_r1`、`match_baseline_r2`；报告 `outputs/report/baseline_left150/` |

基线两局明细（`match.json` 的 `score` = 有效手击）：

| 局 | 我方位置 | 比分（我方:对手） | 我方命中 | 被击中 | 摔倒 | 射程内(≤0.9 m) | 间距中位 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | 红 | 4 : 50 | 4 | 50 | 0 | 47.8 s（79.7%） | 0.72 m |
| r2 | 蓝 | 1 : 26 | 1 | 26 | 0 | 36.6 s（61.0%） | 0.88 m |

结论：基线稳定复现 EXP-29 的「4 命中、0 摔倒、贴身对轰但被打更多」。

---

## 3. 方法约束

1. **一次只改一个变量**，150 轮为最小可信预算（64 轮只验「能起、显存够」）。
2. 每个实验先占 [04 §2.0 登记表](file:///home/yjh/H-Bot/docs/阶段文档/训练路线/04-RL-策略微调整.md) 一行，跑完回填。
3. 每炉产物落到 `/mnt/hbotdata/tmp/<name>/`，checkpoint 间隔取 300 s（9 份 → 5 份），控制磁盘。
4. 任何文件改动追加到 [训练改动清单](file:///home/yjh/H-Bot/docs/阶段文档/训练改动清单与预期检验-20261106.md)，写明改动/原因/回退/预期后果/失败判定。
5. **不动** `/mnt/hbotdata/tmp/HoloMotion/holoboxing/training/envs/mujoco_rewards.py` 之外的既有未提交改动；只做奖励权重与新增项的增量编辑，不回退他人改动。
6. 不修改官方门禁口径；不删除既有实验产物（磁盘不足时只做汇报，交用户决定）。

---

## 4. 实验设计

### EXP-45（零训练，先做）：基线 + 固定半蹲位姿偏置 A/B

依据：EXP-33 实测「半蹲（骨盆点 z −0.06、踝/腕点 z +0.06）在攻防两端都更好」（3 命中 vs 0、被击中 39 vs 62），但当时用在 `boxing-rl-300y` 上；本轮把它搬到当前最好的 `left150` 上做纯推理对照，零训练成本。

- A 组：`ours_left150.onnx` 原样，atk11 红蓝各 1 局。
- B 组：同一 ONNX 加偏置 → `/mnt/hbotdata/tmp/ours_left150_crouch.onnx`，红蓝各 1 局。
- 判定：B 组命中合计 > A 组且被击中合计 ≤ A 组 → 采信半蹲为后续导出默认；否则放弃。

### EXP-46（训练，单变量）：按 EXP-45 结果二选一（决策规则预先写死）

- **分支 1（EXP-45 采信半蹲，且 A/B 命中差异显著）**：奖励表**一项不改**，只把训练预算从 150 加到 **300 轮**（起点 `boxing-rl-left150/model_150.pt`，`standing`、64 env、种子 42）。变量 = 训练预算。
- **分支 2（EXP-45 无效或半蹲无明显收益）**：起点同上、150 轮、`standing`，**只改 `punch_speed_shaping` 与 `punch_speed_shaping_left` 权重 6.0 → 9.0**（出拳塑形，管「手腕朝敌速度 × 拳面朝敌」的分值），其余全不动。变量 = 出拳塑形权重。

失败判定（任一触发即判本轮无效，进入下一单变量实验）：
- 有效手击 ≤ 基线 4（红方局）且 被击中 ≥ 基线 50；
- 出现摔倒 ≥ 1；
- 射程内时长比基线下降 > 50%。

### 后续单变量队列（仅在上一轮失败时启用，按序）
1. `combo_punch_reward` 连击权重 2.0 → 4.0（提高连续出拳动力）。
2. `idle_penalty` 站桩惩罚 0.05 → 0.15。
3. `action_rate_l2` 动作抖动惩罚 −0.005 → −0.02（要求「快出快收」，减少贴身磨蹭）。
4. 防守项：`defense`/`block` 相关奖励权重上调（需先 grep 确认实际注册名，不得猜）。

连续两轮无提升 → 停止并请示方向（属于用户规定的必须停下情形）。

---

## 5. 测量方法（固定、可复现）

新增一次性测量脚本 `tools/round_metrics.py`（只读、不改仓库其它文件），对单个 `match.json` 输出：

| 指标 | 定义 | 数据来源 |
| --- | --- | --- |
| 有效手击 | `score` 该侧结尾值 | `match.json` `frames/score` 或 `summary` |
| 摔倒/KO | `events` 中 `type` 含 KO/fall 的该侧计数 | `summary` / `events` |
| 射程内时长 | `‖root_xy_A − root_xy_B‖ ≤ 0.9 m` 的帧数 × 0.02 s | `replay.hdf5` `frames/state`（0:2 与 100:102） |
| 出拳次数 | 手腕关节速度超过阈值的事件，按 200 ms 归并 | `match.json` `frames/*/joint_velocity`，索引由 `JOINT_NAMES` 校验 |

关节索引**不得靠命名推断**：先 `grep -n "JOINT_NAMES" holoboxing/...` 取定义并打印名单核对长度 29，再定位 `*_wrist_yaw_link` 对应下标；probe 结果写入脚本注释。阈值先用「零动作对照」标定（静止时手腕速度上界），避免把手抖计成出拳。

---

## 6. 变更文件清单

| 文件 | 改动 |
| --- | --- |
| `tools/round_metrics.py` | 新增，只读分析脚本（第 5 节指标） |
| `/mnt/hbotdata/tmp/HoloMotion/.../mujoco_rewards.py` | 仅当进入 EXP-46 分支 2：`punch_speed_shaping` 权重 6.0 → 9.0（该行第 918 行附近，注册表元组第 2 项）；其余行不动 |
| `/mnt/hbotdata/tmp/launch_exp46.sh` | 新增启动脚本（仿 EXP-44，含 checkpoint 间隔 300 s） |
| `docs/阶段文档/训练路线/04-RL-策略微调整.md` | 追加 EXP-45/46 登记行并回填结果 |
| `docs/阶段文档/训练改动清单与预期检验-20261106.md` | 追加本轮全部文件改动记录 |

不新建其它文档；不修改 `submit/` 下既有产物；不执行任何 git 写操作。

---

## 7. 验证步骤

1. 导出 ONNX 后自检 `max_abs_error < 1e-4`（基线 3.99e-06）。
2. 每轮训练结束：`pgrep` 确认退出 → 导出 → 红蓝各一局 → `round_metrics.py` 出表 → 与基线表逐列对比。
3. 达标（第 4 级）后：整理最终 checkpoint、ONNX、对比表、有效/无效改动结论。
4. 每完成一个里程碑立即简短汇报（基线已完成，已汇报）。

## 8. 风险与预算

- 磁盘：可用 3.8 GB，最多再容纳约 2~3 炉；EXP-45 不占新产物（仅 1 份 ONNX ~4 MB）。
- 内存：训练 64 env 峰值约 7 GB 显存、约 8 GB 内存，需在无对局进程并行时启动。
- 时间：EXP-45 约 8~12 min（4 局）；EXP-46 约 8 min（150 轮）+ 4 局对局。

## 9. 需用户批准的点

1. 新增 `tools/round_metrics.py`。
2. EXP-46 分支 2 修改 `mujoco_rewards.py` 的出拳塑形权重（6.0 → 9.0）。
3. 追加 EXP-45/46 登记行与改动清单记录。
4. 允许连续自主执行（训练只按本 spec 的预算与判据推进，不再逐炉请示）。
