# Tasks：拳击策略通过四台阶门禁

> 前置：`spec.md` 已批准。严格按序执行，每步完成即更新 TodoWrite。
> 判据、回退、失败判定见 `spec.md` 第 4、5 节。

## T0 基线（已完成）

- [x] 导出 `/mnt/hbotdata/tmp/boxing-rl-left150/model_150.pt` → `ours_left150.onnx`（max_abs_error 3.99e-06）
- [x] atk11 红蓝各一局（`match_baseline_r1/r2`）
- [x] `tools/analyze_match.py` 出报告 + 射程内统计
- [x] 结果：4/1 命中、0 摔倒、射程内 47.8 s / 36.6 s

## T1 测量脚本

- [ ] 新建 `tools/round_metrics.py`：输入 `match.json` + `replay.hdf5`，输出有效手击、摔倒、射程内、出拳次数
- [ ] 先校验 `JOINT_NAMES` 长度与手腕关节下标（打印名单核对），再写死索引
- [ ] 用基线两局跑通，输出与 `spec.md` 第 2 节表一致（有效手击 4/1、摔倒 0、射程内 47.8/36.6）
- 验证：`python tools/round_metrics.py --match .../match.json --replay .../replay.hdf5`

## T2 EXP-45 半蹲 A/B（零训练）

- [ ] 生成 `ours_left150_crouch.onnx`：骨盆目标点 z −0.06 m，双踝与双腕目标点 z +0.06 m（只平移），复用 EXP-33 的偏置脚本或按同法实现
- [ ] 4 局：A 组 ×2（红/蓝）、B 组 ×2（红/蓝）
- [ ] `round_metrics.py` 出对比表
- 判定：B 命中合计 > A 且 被击中合计 ≤ A → 采信半蹲

## T3 EXP-46 训练（单变量，按 EXP-45 结果选分支）

- [ ] 分支 1：奖励不动，300 轮；分支 2：`punch_speed_shaping(_left)` 6.0 → 9.0，150 轮
- [ ] `launch_exp46.sh`：`standing`、64 env、种子 42、checkpoint 间隔 300 s、输出 `/mnt/hbotdata/tmp/boxing-rl-exp46`
- [ ] 后台运行并写 `outputs/logs/exp46.log`；给用户四件套查看命令
- [ ] 完成后 `pgrep` 自证退出，导出 ONNX 并自检

## T4 评测与对比

- [ ] 新权重红蓝各一局（采信半蹲则加偏置）
- [ ] `round_metrics.py` 三方对比：基线 / EXP-45 / EXP-46
- [ ] 失败判定检查（命中 ≤4 且 被击中 ≥50 或 摔倒 ≥1 或 射程内降幅 >50%）

## T5 记录

- [ ] 追加 `04` 登记表 EXP-45/46 行并回填
- [ ] 追加改动清单（文件、原因、回退、预期/失败判定）
- [ ] 汇报：命中（左右分开）、被击中、摔倒、比分、射程内、出拳次数、下一步

## T6 收尾（达成第 4 级时）

- [ ] 最终 checkpoint + ONNX 落盘
- [ ] 对比表与「哪些改动有效/无效」结论
- [ ] 若连续两轮无提升 → 停止并请示方向
